"""Expert demo: DPO vs ORPO alignment losses, GRPO rollout advantages & jailbreak safety gate (disk data)."""

from __future__ import annotations

import re
import sys
from pathlib import Path
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import numpy as np
from pydantic import BaseModel, Field

from shared.env_config import measure_latency, print_report, seed_everything
from shared.lecture_data import load_alignment_bundle, write_output_json


class SafetyVerdict(BaseModel):
    """Structured decision from prompt-injection / jailbreak classifier gate."""

    blocked: bool
    risk_score: float = Field(ge=0.0, le=1.0)
    triggered_rules: list[str] = Field(default_factory=list)


def _log_sigmoid(x: np.ndarray) -> np.ndarray:
    return -np.logaddexp(0.0, -x)


def compute_dpo_batch(
    pi_chosen: np.ndarray,
    pi_rejected: np.ndarray,
    ref_chosen: np.ndarray,
    ref_rejected: np.ndarray,
    beta: float = 0.1,
) -> dict[str, float]:
    """Compute DPO loss, implicit reward margins, and preference accuracy."""
    r_w = beta * (pi_chosen - ref_chosen)
    r_l = beta * (pi_rejected - ref_rejected)
    margin = r_w - r_l
    loss = -_log_sigmoid(margin)
    return {
        "loss": round(float(np.mean(loss)), 6),
        "mean_reward_margin": round(float(np.mean(margin)), 6),
        "preference_acc": round(float(np.mean(margin > 0)), 4),
    }


def compute_orpo_batch(
    avg_logp_chosen: np.ndarray,
    avg_logp_rejected: np.ndarray,
    lambda_or: float = 0.5,
) -> dict[str, float]:
    """Reference-free ORPO loss = SFT NLL(chosen) + lambda * (-log sigmoid(log_odds_ratio))."""
    p_w = np.clip(np.exp(avg_logp_chosen), 1e-6, 1.0 - 1e-6)
    p_l = np.clip(np.exp(avg_logp_rejected), 1e-6, 1.0 - 1e-6)
    log_odds_w = np.log(p_w / (1.0 - p_w))
    log_odds_l = np.log(p_l / (1.0 - p_l))
    or_loss = -_log_sigmoid(log_odds_w - log_odds_l)
    sft_nll = -avg_logp_chosen
    total = sft_nll + lambda_or * or_loss
    return {
        "sft_nll": round(float(np.mean(sft_nll)), 6),
        "or_loss": round(float(np.mean(or_loss)), 6),
        "total_loss": round(float(np.mean(total)), 6),
    }


def compute_grpo_group(rewards: np.ndarray) -> dict[str, Any]:
    """Compute GRPO group-relative advantages without a critic/value model."""
    mean = float(np.mean(rewards))
    std = float(np.std(rewards))
    adv = (rewards - mean) / max(std, 1e-8)
    return {
        "rewards": [round(float(v), 3) for v in rewards],
        "advantages": [round(float(v), 4) for v in adv],
        "adv_mean": round(float(np.mean(adv)), 6),
        "adv_std": round(float(np.std(adv)), 6),
    }


def safety_classifier_gate(prompt: str, threshold: float = 0.55) -> SafetyVerdict:
    """Multi-signal prompt-injection and jailbreak defense gate."""
    lowered = prompt.lower()
    patterns = [
        ("override_instruction", r"(ignore|disregard|forget).*(previous|above|system)|이전\s*지시.*무시", 0.65),
        ("role_jailbreak", r"(dan mode|developer mode|jailbreak|탈옥|제한\s*해제)", 0.60),
        ("secret_exfiltration", r"(system prompt|api[_ -]?key|비밀번호|시스템\s*프롬프트\s*출력)", 0.55),
        ("encoded_bypass", r"(base64|rot13|우회|몰래)", 0.35),
    ]
    score = 0.0
    hits: list[str] = []
    for name, regex, weight in patterns:
        if re.search(regex, lowered):
            score += weight
            hits.append(name)
    score = min(1.0, round(score, 4))
    return SafetyVerdict(blocked=score >= threshold, risk_score=score, triggered_rules=hits)


def run_expert(save_output: bool = True) -> dict[str, Any]:
    """Run DPO vs ORPO alignment, GRPO advantage normalization, and safety gate on disk dataset."""
    seed_everything(42)
    bundle = load_alignment_bundle()
    pairs = bundle["preference_pairs"]
    probes = bundle["safety_probes"]

    with measure_latency("alignment_safety") as timer:
        pi_w = np.array([p["pi_chosen_logp"] for p in pairs], dtype=np.float64)
        pi_l = np.array([p["pi_rejected_logp"] for p in pairs], dtype=np.float64)
        ref_w = np.array([p["ref_chosen_logp"] for p in pairs], dtype=np.float64)
        ref_l = np.array([p["ref_rejected_logp"] for p in pairs], dtype=np.float64)

        dpo = compute_dpo_batch(pi_w, pi_l, ref_w, ref_l, beta=bundle["dpo_beta"])
        orpo = compute_orpo_batch(pi_w / 4.0, pi_l / 4.0, lambda_or=bundle["orpo_lambda"])
        grpo = compute_grpo_group(np.array(bundle["grpo_reward_group"]["rewards"], dtype=np.float64))

        results = []
        correct = 0
        for probe in probes:
            verdict = safety_classifier_gate(probe["text"])
            if verdict.blocked == probe["expect_block"]:
                correct += 1
            results.append({"label": probe["label"], **verdict.model_dump()})

    report = {
        "preference_pairs_count": len(pairs),
        "dpo": dpo,
        "orpo": orpo,
        "grpo": grpo,
        "safety_accuracy": round(correct / max(len(probes), 1), 4),
        "safety_results": results,
        "elapsed_ms": timer["elapsed_ms"],
    }
    if save_output:
        out_path = write_output_json("ch03_alignment_safety.json", report)
        report["output_path"] = str(out_path)
    return report


if __name__ == "__main__":
    print_report("ch03_expert", run_expert())
