"""Beginner demo: Minimal DPO loss and GRPO group-relative advantage."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import numpy as np

from shared.env_config import print_report, seed_everything
from shared.lecture_data import load_alignment_bundle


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
    """Run minimal DPO margin and GRPO group advantage demo on disk alignment data."""
    seed_everything(42)
    bundle = load_alignment_bundle()
    p0 = bundle["preference_pairs"][0]
    loss_good = dpo_loss(
        pi_w=p0["pi_chosen_logp"],
        pi_l=p0["pi_rejected_logp"],
        ref_w=p0["ref_chosen_logp"],
        ref_l=p0["ref_rejected_logp"],
        beta=bundle["dpo_beta"],
    )
    loss_bad = dpo_loss(
        pi_w=p0["pi_rejected_logp"],
        pi_l=p0["pi_chosen_logp"],
        ref_w=p0["ref_chosen_logp"],
        ref_l=p0["ref_rejected_logp"],
        beta=bundle["dpo_beta"],
    )
    adv = grpo_advantage(bundle["grpo_reward_group"]["rewards"])
    return {
        "dpo_loss_aligned": loss_good,
        "dpo_loss_misaligned": loss_bad,
        "aligned_lower_loss": loss_good < loss_bad,
        "grpo_advantages": adv,
        "grpo_mean": round(float(np.mean(adv)), 4),
    }


if __name__ == "__main__":
    print_report("ch03_beginner", run_beginner())
