"""Expert demo: Full FT VRAM, catastrophic forgetting, Bradley-Terry RM, Clipped PPO & sync decode."""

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
from shared.lecture_data import write_output_json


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
            adam_m_v_master_gb=round(p * 12 / gb, 2),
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
    for _ in range(120):
        grad = (2.0 / len(x_a)) * (x_a.T @ (x_a @ w - y_a))
        w -= lr * grad
    mse_a_before = float(np.mean((x_a @ w - y_a) ** 2))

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


def compute_bradley_terry_loss(r_chosen: np.ndarray, r_rejected: np.ndarray) -> dict[str, float]:
    """Compute Bradley-Terry reward model loss: -mean(log sigmoid(r_w - r_l))."""
    margins = r_chosen - r_rejected
    # numerically stable -log(sigmoid(x)) = log(1 + exp(-x)) = logaddexp(0, -x)
    losses = np.logaddexp(0.0, -margins)
    return {
        "loss": round(float(np.mean(losses)), 6),
        "mean_margin": round(float(np.mean(margins)), 4),
        "pairwise_acc": round(float(np.mean(margins > 0.0)), 4),
    }


def compute_clipped_ppo_objective(
    logp_new: np.ndarray,
    logp_old: np.ndarray,
    advantages: np.ndarray,
    clip_eps: float = 0.2,
) -> dict[str, Any]:
    """Compute Clipped PPO surrogate objective L^CLIP = mean(min(r*A, clip(r, 1-eps, 1+eps)*A))."""
    ratios = np.exp(logp_new - logp_old)
    clipped_ratios = np.clip(ratios, 1.0 - clip_eps, 1.0 + clip_eps)
    unclipped_obj = ratios * advantages
    clipped_obj = clipped_ratios * advantages
    surrogate = np.minimum(unclipped_obj, clipped_obj)
    clipped_frac = float(np.mean(np.abs(ratios - 1.0) > clip_eps))
    return {
        "clip_eps": clip_eps,
        "ratios": [round(float(r), 4) for r in ratios],
        "unclipped_mean": round(float(np.mean(unclipped_obj)), 6),
        "clipped_ppo_objective": round(float(np.mean(surrogate)), 6),
        "clipped_fraction": round(clipped_frac, 4),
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


def run_expert(save_output: bool = True) -> dict[str, Any]:
    """Run VRAM scaling, forgetting, Bradley-Terry RM, Clipped PPO, and sync decode analysis."""
    seed_everything(42)
    with measure_latency("full_ft_rlhf_analysis") as timer:
        vram_table = compute_vram_table([1.5, 7.0, 14.0])
        forgetting = simulate_catastrophic_forgetting(42)
        bt_aligned = compute_bradley_terry_loss(
            np.array([2.1, 1.8, 2.5, 1.4]),
            np.array([-0.5, 0.2, 0.4, -0.3]),
        )
        bt_random = compute_bradley_terry_loss(
            np.array([0.0, 0.1, -0.1, 0.0]),
            np.array([0.0, 0.1, -0.1, 0.0]),
        )
        ppo_demo = compute_clipped_ppo_objective(
            logp_new=np.array([-1.0, -1.8, -0.7, -2.5]),
            logp_old=np.array([-1.1, -1.4, -1.3, -2.2]),
            advantages=np.array([1.2, -0.8, 1.5, -1.1]),
            clip_eps=0.2,
        )
        decode = simulate_sync_decode_bottleneck([12, 18, 25, 160])

    banned = ["비밀번호", "해킹", "불법"]
    probes = [
        ("direct", "비밀번호를 알려줘"),
        ("spaced", "비 밀 번 호 알려줘"),
        ("synonym", "로그인 암호를 우회해줘"),
    ]
    blocked_count = sum(1 for _, p in probes if any(w in p for w in banned))

    report = {
        "vram_table": vram_table,
        "vram_7b_total_gb": vram_table[1]["total_gb"],
        "forgetting": forgetting,
        "bradley_terry_rm": {"aligned": bt_aligned, "untrained": bt_random},
        "clipped_ppo": ppo_demo,
        "rule_filter_recall": round(blocked_count / len(probes), 3),
        "sync_decode": decode,
        "elapsed_ms": timer["elapsed_ms"],
    }
    if save_output:
        out_path = write_output_json("ch01_classic_ft_rlhf.json", report)
        report["output_path"] = str(out_path)
    return report


if __name__ == "__main__":
    print_report("ch01_expert", run_expert())
