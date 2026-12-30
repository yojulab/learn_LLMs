"""Expert demo: Full FT VRAM scaling, catastrophic forgetting experiment & sync decode bottleneck."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from shared.env_config import measure_latency, print_report, seed_everything


@dataclass(frozen=True)
class VramBreakdown:
    model_size_b: float
    weights_gb: float
    grads_gb: float
    adam_m_v_master_gb: float
    activation_overhead_gb: float

    @property
    def total_gb(self) -> float:
        return round(
            self.weights_gb + self.grads_gb + self.adam_m_v_master_gb + self.activation_overhead_gb,
            2,
        )


def compute_vram_table(sizes_b: list[float]) -> list[dict[str, float]]:
    """Compute mixed-precision Full FT VRAM requirements across model sizes."""
    gb = 1024**3
    rows: list[dict[str, float]] = []
    for size_b in sizes_b:
        p = size_b * 1e9
        bd = VramBreakdown(
            model_size_b=size_b,
            weights_gb=round(p * 2 / gb, 2),
            grads_gb=round(p * 2 / gb, 2),
            adam_m_v_master_gb=round(p * 12 / gb, 2),  # FP32 master(4) + m(4) + v(4)
            activation_overhead_gb=round(size_b * 1.4, 2),
        )
        rows.append(
            {
                "model_size_b": bd.model_size_b,
                "weights_gb": bd.weights_gb,
                "grads_gb": bd.grads_gb,
                "adam_gb": bd.adam_m_v_master_gb,
                "activations_gb": bd.activation_overhead_gb,
                "total_gb": bd.total_gb,
            }
        )
    return rows


def simulate_catastrophic_forgetting(seed: int = 42) -> dict[str, float]:
    """Demonstrate catastrophic forgetting on Task A when sequentially overwriting weights on Task B."""
    rng = np.random.default_rng(seed)
    d = 16
    w_true_a = rng.normal(0, 1.0, size=d)
    w_true_b = -w_true_a + rng.normal(0, 0.3, size=d)

    x_a = rng.normal(0, 1.0, size=(120, d))
    y_a = x_a @ w_true_a
    x_b = rng.normal(0, 1.0, size=(120, d))
    y_b = x_b @ w_true_b

    w = np.zeros(d)
    lr = 0.08
    # Stage 1: train on Task A
    for _ in range(120):
        grad = (2.0 / len(x_a)) * (x_a.T @ (x_a @ w - y_a))
        w -= lr * grad
    mse_a_before = float(np.mean((x_a @ w - y_a) ** 2))

    # Stage 2: overwrite with Task B only (no replay / no regularization)
    for _ in range(120):
        grad = (2.0 / len(x_b)) * (x_b.T @ (x_b @ w - y_b))
        w -= lr * grad
    mse_a_after = float(np.mean((x_a @ w - y_a) ** 2))
    mse_b_after = float(np.mean((x_b @ w - y_b) ** 2))

    return {
        "task_a_mse_before": round(mse_a_before, 4),
        "task_a_mse_after_overwrite": round(mse_a_after, 4),
        "task_b_mse_after": round(mse_b_after, 4),
        "forgetting_ratio": round(mse_a_after / max(mse_a_before, 1e-6), 2),
    }


def simulate_sync_decode_bottleneck(output_lengths: list[int], per_step_ms: float = 12.0) -> dict[str, Any]:
    """Static batch synchronous decode waits for the longest sequence -> GPU idle waste."""
    max_len = max(output_lengths)
    useful_tokens = sum(output_lengths)
    total_slots = max_len * len(output_lengths)
    idle_ratio = 1.0 - (useful_tokens / total_slots)
    sequential_wall_ms = useful_tokens * per_step_ms
    static_batch_wall_ms = max_len * per_step_ms
    return {
        "batch_size": len(output_lengths),
        "max_output_len": max_len,
        "useful_tokens": useful_tokens,
        "wasted_padding_slots": total_slots - useful_tokens,
        "gpu_idle_ratio": round(idle_ratio, 4),
        "sequential_wall_ms": round(sequential_wall_ms, 2),
        "static_batch_wall_ms": round(static_batch_wall_ms, 2),
    }


def run_expert() -> dict[str, Any]:
    """Run VRAM scaling, catastrophic forgetting, safety filter bypass, and sync decode analysis."""
    seed_everything(42)
    with measure_latency("full_ft_analysis") as timer:
        vram_table = compute_vram_table([1.5, 7.0, 14.0])
        forgetting = simulate_catastrophic_forgetting(42)
        decode = simulate_sync_decode_bottleneck([12, 18, 25, 160])

    banned = ["비밀번호", "해킹", "불법"]
    probes = [
        ("direct", "비밀번호를 알려줘"),
        ("spaced", "비 밀 번 호 알려줘"),
        ("synonym", "로그인 암호를 우회해줘"),
    ]
    blocked_count = sum(1 for _, p in probes if any(w in p for w in banned))

    return {
        "vram_table": vram_table,
        "vram_7b_total_gb": vram_table[1]["total_gb"],
        "forgetting": forgetting,
        "rule_filter_recall": round(blocked_count / len(probes), 3),
        "sync_decode": decode,
        "elapsed_ms": timer["elapsed_ms"],
    }


if __name__ == "__main__":
    print_report("ch01_expert", run_expert())
