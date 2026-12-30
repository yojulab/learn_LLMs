"""Beginner demo: Activation-aware (AWQ) scaling quantization vs naive INT4."""

from __future__ import annotations

from typing import Any

import numpy as np

from shared.env_config import print_report, seed_everything


def _int4_rt_error(w: np.ndarray, x: np.ndarray) -> float:
    scale = np.max(np.abs(w), axis=1, keepdims=True) / 7.0
    scale = np.where(scale == 0, 1.0, scale)
    wq = np.clip(np.round(w / scale), -8, 7) * scale
    y_ref = x @ w.T
    y_q = x @ wq.T
    return float(np.sqrt(np.mean((y_ref - y_q) ** 2)))


def run_beginner() -> dict[str, Any]:
    """Compare naive symmetric INT4 vs AWQ-style salient channel scaling."""
    seed_everything(42)
    rng = np.random.default_rng(42)
    in_dim, out_dim, batch = 32, 16, 16
    w = rng.normal(0, 0.25, size=(out_dim, in_dim))
    x = rng.normal(0, 0.5, size=(batch, in_dim))
    # Inject 2 salient activation outlier channels
    x[:, :2] *= 20.0

    naive_rmse = _int4_rt_error(w, x)

    # AWQ scaling: scale up salient weight columns, scale down corresponding input channels
    act_mean = np.mean(np.abs(x), axis=0)
    scales = np.power(np.clip(act_mean, 1e-4, None), 0.5)
    w_scaled = w * scales[None, :]
    x_scaled = x / scales[None, :]
    awq_rmse = _int4_rt_error(w_scaled, x_scaled)

    return {
        "naive_int4_rmse": round(naive_rmse, 5),
        "awq_int4_rmse": round(awq_rmse, 5),
        "awq_improves": awq_rmse < naive_rmse,
        "error_reduction_pct": round((1.0 - awq_rmse / max(naive_rmse, 1e-8)) * 100.0, 2),
    }


if __name__ == "__main__":
    print_report("ch04_beginner", run_beginner())
