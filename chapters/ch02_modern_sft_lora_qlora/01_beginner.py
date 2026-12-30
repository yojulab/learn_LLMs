"""Beginner demo: Instruction SFT response-only loss mask & LoRA B=0 init (disk SFT data)."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import numpy as np

from shared.env_config import print_report, seed_everything
from shared.lecture_data import load_sft_pairs


def build_sft_labels(prompt_ids: list[int], response_ids: list[int], ignore_index: int = -100) -> list[int]:
    """Mask prompt tokens with ignore_index so loss is computed only on response tokens."""
    return [ignore_index] * len(prompt_ids) + list(response_ids)


def run_beginner() -> dict[str, Any]:
    """Run minimal SFT loss masking and LoRA zero-init identity check."""
    seed_everything(42)
    rng = np.random.default_rng(42)
    sample = load_sft_pairs()[0]
    labels = build_sft_labels(sample["prompt_token_ids"], sample["response_token_ids"])

    d_in, d_out, rank = 32, 32, 4
    w_base = rng.normal(0, 0.2, size=(d_out, d_in))
    a = rng.normal(0, 0.05, size=(rank, d_in))
    b = np.zeros((d_out, rank))  # Standard LoRA B=0 init
    x = rng.normal(0, 1.0, size=(d_in,))

    y_base = w_base @ x
    y_lora = (w_base + (8.0 / rank) * (b @ a)) @ x
    max_diff = float(np.max(np.abs(y_base - y_lora)))
    return {
        "sft_sample_id": sample["id"],
        "labels": labels,
        "masked_tokens": sum(1 for v in labels if v == -100),
        "supervised_tokens": sum(1 for v in labels if v != -100),
        "lora_step0_max_diff": round(max_diff, 12),
    }


if __name__ == "__main__":
    print_report("ch02_beginner", run_beginner())
