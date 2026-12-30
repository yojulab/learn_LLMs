"""Expert demo: SFT masked CE loss (ko_instruction_sft.jsonl), LoRA merge/unmerge & QLoRA NF4."""

from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import numpy as np

from shared.env_config import measure_latency, print_report, seed_everything
from shared.lecture_data import load_sft_pairs, write_output_json

NF4_CODEBOOK = np.array(
    [
        -1.0,
        -0.6961928,
        -0.52507305,
        -0.3949175,
        -0.2844414,
        -0.18477343,
        -0.09105004,
        0.0,
        0.0795803,
        0.1609302,
        0.2461123,
        0.33791524,
        0.44070983,
        0.562617,
        0.72295684,
        1.0,
    ],
    dtype=np.float32,
)


def masked_cross_entropy(logits: np.ndarray, labels: np.ndarray, ignore_index: int = -100) -> float:
    """Compute mean cross-entropy strictly over unmasked response tokens."""
    shifted = logits - logits.max(axis=-1, keepdims=True)
    probs = np.exp(shifted) / np.exp(shifted).sum(axis=-1, keepdims=True)
    mask = labels != ignore_index
    valid_probs = probs[mask, labels[mask]]
    return float(-np.mean(np.log(np.clip(valid_probs, 1e-12, 1.0))))


@dataclass
class LoRALinear:
    """Low-Rank Adaptation layer supporting exact merge and unmerge."""

    weight: np.ndarray
    a: np.ndarray
    b: np.ndarray
    alpha: float = 16.0
    merged: bool = False

    @property
    def rank(self) -> int:
        return int(self.a.shape[0])

    @property
    def scaling(self) -> float:
        return self.alpha / self.rank

    def forward(self, x: np.ndarray) -> np.ndarray:
        if self.merged:
            return x @ self.weight.T
        delta = (self.b @ self.a) * self.scaling
        return x @ (self.weight + delta).T

    def merge(self) -> None:
        if not self.merged:
            self.weight = self.weight + (self.b @ self.a) * self.scaling
            self.merged = True

    def unmerge(self) -> None:
        if self.merged:
            self.weight = self.weight - (self.b @ self.a) * self.scaling
            self.merged = False


def nf4_quantize_dequantize(w: np.ndarray, block_size: int = 64) -> tuple[np.ndarray, dict[str, float]]:
    """Block-wise 4-bit NF4 quantization with Double Quantization byte accounting."""
    flat = w.astype(np.float32).ravel()
    pad_len = (-len(flat)) % block_size
    padded = np.pad(flat, (0, pad_len), mode="constant")
    blocks = padded.reshape(-1, block_size)

    absmax = np.max(np.abs(blocks), axis=1, keepdims=True)
    absmax = np.where(absmax == 0, 1.0, absmax)
    normed = blocks / absmax

    idx = np.argmin(np.abs(normed[..., None] - NF4_CODEBOOK[None, None, :]), axis=-1)
    recon = (NF4_CODEBOOK[idx] * absmax).ravel()[: len(flat)].reshape(w.shape)

    n_params = w.size
    n_blocks = blocks.shape[0]
    fp16_bytes = n_params * 2.0
    nf4_bytes = n_params * 0.5
    scale_fp32_bytes = n_blocks * 4.0
    scale_dq_bytes = n_blocks * 1.0 + max(1, n_blocks // 256) * 4.0
    total_dq_bytes = nf4_bytes + scale_dq_bytes
    rmse = float(np.sqrt(np.mean((w.astype(np.float32) - recon) ** 2)))

    stats = {
        "rmse": round(rmse, 6),
        "fp16_bits_per_param": 16.0,
        "nf4_no_dq_bits_per_param": round((nf4_bytes + scale_fp32_bytes) * 8.0 / n_params, 3),
        "nf4_double_quant_bits_per_param": round(total_dq_bytes * 8.0 / n_params, 3),
        "compression_vs_fp16": round(fp16_bytes / total_dq_bytes, 2),
    }
    return recon, stats


def run_expert(save_output: bool = True) -> dict[str, Any]:
    """Run SFT masked loss on disk pairs, LoRA merge/unmerge equivalence, and QLoRA NF4 double quant."""
    seed_everything(42)
    rng = np.random.default_rng(42)
    sft_rows = load_sft_pairs()

    with measure_latency("sft_lora_qlora") as timer:
        # 1. Response-only SFT masked cross-entropy across all loaded pairs
        vocab = 1000
        losses: list[float] = []
        total_masked = 0
        total_supervised = 0
        for row in sft_rows:
            prompt_ids = row["prompt_token_ids"]
            resp_ids = row["response_token_ids"]
            labels = np.array([-100] * len(prompt_ids) + resp_ids)
            total_masked += int(np.sum(labels == -100))
            total_supervised += int(np.sum(labels != -100))
            logits = rng.normal(0, 1.0, size=(len(labels), vocab))
            losses.append(masked_cross_entropy(logits, labels, ignore_index=-100))
        mean_sft_loss = float(np.mean(losses))

        # 2. LoRA merge/unmerge equivalence
        d_in, d_out, rank = 128, 128, 8
        base_w = rng.normal(0, 0.2, size=(d_out, d_in))
        a = rng.normal(0, 0.05, size=(rank, d_in))
        b = rng.normal(0, 0.05, size=(d_out, rank))
        x = rng.normal(0, 1.0, size=(4, d_in))

        layer = LoRALinear(weight=base_w.copy(), a=a, b=b, alpha=16.0)
        y_unmerged = layer.forward(x)
        layer.merge()
        y_merged = layer.forward(x)
        layer.unmerge()
        merge_max_diff = float(np.max(np.abs(y_unmerged - y_merged)))
        weight_restore_err = float(np.max(np.abs(layer.weight - base_w)))

        trainable_params = a.size + b.size
        trainable_ratio = trainable_params / base_w.size

        # 3. QLoRA NF4 Double Quantization
        _, q_stats = nf4_quantize_dequantize(base_w, block_size=64)

    report = {
        "sft_pairs_count": len(sft_rows),
        "sft_total_masked_tokens": total_masked,
        "sft_total_supervised_tokens": total_supervised,
        "sft_masked_loss": round(mean_sft_loss, 4),
        "lora_rank": rank,
        "lora_trainable_params_ratio": round(trainable_ratio, 4),
        "merge_output_max_diff": merge_max_diff,
        "unmerge_weight_max_err": weight_restore_err,
        "qlora_nf4": q_stats,
        "elapsed_ms": timer["elapsed_ms"],
    }
    if save_output:
        out_path = write_output_json("ch02_lora_qlora.json", report)
        report["output_path"] = str(out_path)
    return report


if __name__ == "__main__":
    print_report("ch02_expert", run_expert())
