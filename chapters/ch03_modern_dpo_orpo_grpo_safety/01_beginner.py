"""Beginner demo: Minimal DPO loss and GRPO group-relative advantage."""

from __future__ import annotations

from typing import Any

import numpy as np

from shared.env_config import print_report, seed_everything


def _log_sigmoid(x: float) -> float:
    return float(-np.logaddexp(0.0, -x))


def dpo_loss(pi_w: float, pi_l: float, ref_w: float, ref_l: float, beta: float = 0.1) -> float:
    """Compute single-pair DPO loss."""
    margin = beta * ((pi_w - ref_w) - (pi_l - ref_l))
    return round(-_log_sigmoid(margin), 6)


def grpo_advantage(rewards: list[float]) -> list[float]:
    """Normalize group rewards into zero-mean unit-variance relative advantages."""
    arr = np.array(rewards, dtype=np.float64)
    adv = (arr - arr.mean()) / (arr.std() + 1e-8)
    return [round(float(v), 4) for v in adv]


def run_beginner() -> dict[str, Any]:
    """Run minimal DPO margin and GRPO group advantage demo."""
    seed_everything(42)
    loss_good = dpo_loss(pi_w=-1.2, pi_l=-3.5, ref_w=-2.0, ref_l=-2.0, beta=0.2)
    loss_bad = dpo_loss(pi_w=-3.5, pi_l=-1.2, ref_w=-2.0, ref_l=-2.0, beta=0.2)
    adv = grpo_advantage([0.0, 0.2, 1.0, 0.8, 0.0, 1.0])
    return {
        "dpo_loss_aligned": loss_good,
        "dpo_loss_misaligned": loss_bad,
        "aligned_lower_loss": loss_good < loss_bad,
        "grpo_advantages": adv,
        "grpo_mean": round(float(np.mean(adv)), 4),
    }


if __name__ == "__main__":
    print_report("ch03_beginner", run_beginner())
