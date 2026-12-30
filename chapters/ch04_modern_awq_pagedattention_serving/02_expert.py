"""Expert demo: GGUF super-block quant, AWQ scaling, PagedAttention, Continuous Batching & FastAPI."""

from __future__ import annotations

import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import numpy as np
from fastapi import FastAPI
from fastapi.testclient import TestClient
from pydantic import BaseModel, Field

from shared.env_config import measure_latency, print_report, seed_everything
from shared.lecture_data import load_serving_workload, write_output_json


def gguf_super_block_quantize(
    w: np.ndarray,
    super_block_size: int = 256,
    sub_block_size: int = 32,
) -> dict[str, Any]:
    """GGUF Q4_K-style hierarchical super-block quantization (sub-block scales quantized to 6-bit)."""
    flat = w.astype(np.float32).ravel()
    pad_len = (-len(flat)) % super_block_size
    padded = np.pad(flat, (0, pad_len), mode="constant")
    n_super = len(padded) // super_block_size
    n_sub_per_super = super_block_size // sub_block_size

    recon = np.zeros_like(padded)
    for sb in range(n_super):
        s_start = sb * super_block_size
        block = padded[s_start : s_start + super_block_size].reshape(n_sub_per_super, sub_block_size)
        sub_absmax = np.max(np.abs(block), axis=1)
        d_super = float(np.max(sub_absmax)) / 63.0 if np.max(sub_absmax) > 0 else 1.0
        # Quantize sub-block scales to 6-bit unsigned integer [0, 63]
        q_scales = np.clip(np.round(sub_absmax / d_super), 0, 63)
        sub_scales = (q_scales * d_super) / 7.0
        sub_scales = np.where(sub_scales == 0, 1e-8, sub_scales)[:, None]
        q_vals = np.clip(np.round(block / sub_scales), -8, 7)
        recon[s_start : s_start + super_block_size] = (q_vals * sub_scales).ravel()

    recon = recon[: len(flat)].reshape(w.shape)
    rmse = float(np.sqrt(np.mean((w.astype(np.float32) - recon) ** 2)))

    # Q4_K byte accounting per 256 weights: 128B (4-bit) + 12B (6-bit scales/mins) + 4B (FP16 d/dmin) = 144B (4.5 bpw)
    q4k_bytes_per_super = (super_block_size * 0.5) + 12.0 + 4.0
    total_q4k_bytes = n_super * q4k_bytes_per_super
    bits_per_weight = (total_q4k_bytes * 8.0) / max(1, len(padded))
    fp16_bytes = len(padded) * 2.0
    return {
        "super_block_size": super_block_size,
        "sub_block_size": sub_block_size,
        "num_super_blocks": n_super,
        "bits_per_weight": round(bits_per_weight, 3),
        "compression_vs_fp16": round(fp16_bytes / max(total_q4k_bytes, 1.0), 2),
        "rmse": round(rmse, 6),
    }


def compare_awq_vs_naive(seed: int = 42) -> dict[str, float]:
    """Quantify output RMSE reduction of AWQ channel scaling over naive INT4."""
    rng = np.random.default_rng(seed)
    w = rng.normal(0, 0.2, size=(32, 64))
    x = rng.normal(0, 0.5, size=(24, 64))
    x[:, [0, 7, 19]] *= 25.0

    def _quant_rmse(wt: np.ndarray, xt: np.ndarray) -> float:
        s = np.max(np.abs(wt), axis=1, keepdims=True) / 7.0
        s = np.where(s == 0, 1.0, s)
        wq = np.clip(np.round(wt / s), -8, 7) * s
        return float(np.sqrt(np.mean((xt @ wt.T - xt @ wq.T) ** 2)))

    naive = _quant_rmse(w, x)
    act_scale = np.power(np.clip(np.mean(np.abs(x), axis=0), 1e-4, None), 0.5)
    awq = _quant_rmse(w * act_scale[None, :], x / act_scale[None, :])
    return {
        "naive_rmse": round(naive, 5),
        "awq_rmse": round(awq, 5),
        "reduction_pct": round((1.0 - awq / max(naive, 1e-8)) * 100.0, 2),
    }


@dataclass
class PagedKVBlockManager:
    """vLLM-style virtual-to-physical KV-cache block table manager."""

    total_blocks: int
    block_size: int = 4
    free_blocks: list[int] = field(init=False)
    page_tables: dict[str, list[int]] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.free_blocks = list(range(self.total_blocks))

    def allocate_for_seq(self, seq_id: str, total_tokens: int) -> bool:
        needed = (total_tokens + self.block_size - 1) // self.block_size
        current = self.page_tables.get(seq_id, [])
        delta = needed - len(current)
        if delta <= 0:
            return True
        if delta > len(self.free_blocks):
            return False
        for _ in range(delta):
            current.append(self.free_blocks.pop(0))
        self.page_tables[seq_id] = current
        return True

    def free_seq(self, seq_id: str) -> None:
        blocks = self.page_tables.pop(seq_id, [])
        self.free_blocks.extend(blocks)

    @property
    def used_blocks(self) -> int:
        return self.total_blocks - len(self.free_blocks)


def simulate_continuous_batching(
    output_lengths: list[int],
    max_batch: int = 4,
    step_ms: float = 10.0,
) -> dict[str, Any]:
    """Compare static batching vs iteration-level continuous batching throughput."""
    static_steps = 0
    for i in range(0, len(output_lengths), max_batch):
        wave = output_lengths[i : i + max_batch]
        static_steps += max(wave)

    queue = list(output_lengths)
    active: list[int] = []
    cb_steps = 0
    while queue or active:
        while queue and len(active) < max_batch:
            active.append(queue.pop(0))
        cb_steps += 1
        active = [rem - 1 for rem in active if rem - 1 > 0]

    total_tokens = sum(output_lengths)
    static_tps = total_tokens / ((static_steps * step_ms) / 1000.0)
    cb_tps = total_tokens / ((cb_steps * step_ms) / 1000.0)
    return {
        "total_tokens": total_tokens,
        "static_steps": static_steps,
        "continuous_steps": cb_steps,
        "static_tps": round(static_tps, 2),
        "continuous_tps": round(cb_tps, 2),
        "speedup_ratio": round(cb_tps / max(static_tps, 1e-6), 2),
    }


class ChatMessage(BaseModel):
    role: str
    content: str


class ChatCompletionRequest(BaseModel):
    model: str = "local-awq-7b"
    messages: list[ChatMessage]
    max_tokens: int = Field(default=64, ge=1, le=512)
    temperature: float = Field(default=0.0, ge=0.0, le=2.0)


def create_serving_app() -> FastAPI:
    """Create an offline OpenAI-compatible FastAPI serving endpoint."""
    app = FastAPI(title="learn_LLMs OpenAI-Compatible Serving")

    @app.post("/v1/chat/completions")
    def chat_completions(req: ChatCompletionRequest) -> dict[str, Any]:
        last_user = req.messages[-1].content if req.messages else ""
        reply = f"[offline-awq-engine] 요청 요약: {last_user[:40]}"
        prompt_tokens = max(1, sum(len(m.content) for m in req.messages) // 3)
        completion_tokens = max(1, len(reply) // 3)
        return {
            "id": "chatcmpl-offline-001",
            "object": "chat.completion",
            "model": req.model,
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": reply},
                    "finish_reason": "stop",
                }
            ],
            "usage": {
                "prompt_tokens": prompt_tokens,
                "completion_tokens": completion_tokens,
                "total_tokens": prompt_tokens + completion_tokens,
            },
            "metrics": {"ttft_ms": 18.5, "tps": 84.2},
        }

    return app


def run_expert(save_output: bool = True) -> dict[str, Any]:
    """Run GGUF super-block, AWQ, PagedAttention, Continuous Batching & FastAPI TestClient."""
    seed_everything(42)
    rng = np.random.default_rng(42)
    workload = load_serving_workload()
    requests = workload["requests"]

    with measure_latency("serving_pipeline") as timer:
        gguf = gguf_super_block_quantize(rng.normal(0, 0.2, size=(32, 64)))
        awq = compare_awq_vs_naive(42)

        kv_mgr = PagedKVBlockManager(
            total_blocks=workload["total_kv_blocks"],
            block_size=workload["block_size"],
        )
        alloc_a = kv_mgr.allocate_for_seq(requests[0]["req_id"], requests[0]["prompt_tokens"])
        alloc_b = kv_mgr.allocate_for_seq(requests[1]["req_id"], requests[1]["prompt_tokens"])
        used_during = kv_mgr.used_blocks
        kv_mgr.free_seq(requests[0]["req_id"])
        used_after_free = kv_mgr.used_blocks

        output_lengths = [r["output_tokens"] for r in requests]
        batching = simulate_continuous_batching(
            output_lengths,
            max_batch=workload["max_batch"],
            step_ms=workload["step_ms"],
        )

        client = TestClient(create_serving_app())
        resp = client.post(
            "/v1/chat/completions",
            json={
                "model": workload["model"],
                "messages": [{"role": "user", "content": workload["api_test_prompt"]}],
                "max_tokens": 64,
            },
        )
        api_ok = resp.status_code == 200
        api_payload = resp.json()

    report = {
        "workload_requests": len(requests),
        "gguf_q4k": gguf,
        "awq": awq,
        "paged_kv": {
            "alloc_a": alloc_a,
            "alloc_b": alloc_b,
            "used_during": used_during,
            "used_after_free": used_after_free,
        },
        "batching": batching,
        "api_status_code": resp.status_code,
        "api_ok": api_ok,
        "api_total_tokens": api_payload["usage"]["total_tokens"],
        "api_ttft_ms": api_payload["metrics"]["ttft_ms"],
        "api_tps": api_payload["metrics"]["tps"],
        "elapsed_ms": timer["elapsed_ms"],
    }
    if save_output:
        out_path = write_output_json("ch04_serving_metrics.json", report)
        report["output_path"] = str(out_path)
    return report


if __name__ == "__main__":
    print_report("ch04_expert", run_expert())
