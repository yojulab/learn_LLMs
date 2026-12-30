"""Tests for ch03_modern_dpo_orpo_grpo_safety."""

from __future__ import annotations

import importlib.util
from pathlib import Path

HERE = Path(__file__).parent


def _load(filename: str):
    import sys
    mod_name = f"{HERE.name}_{filename.replace(".py", "")}"
    spec = importlib.util.spec_from_file_location(mod_name, HERE / filename)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    sys.modules[mod_name] = mod
    spec.loader.exec_module(mod)
    return mod


def test_beginner_dpo_and_grpo():
    mod = _load("01_beginner.py")
    res = mod.run_beginner()
    assert isinstance(res, dict)
    assert res["aligned_lower_loss"] is True
    assert abs(res["grpo_mean"]) < 1e-3


def test_expert_alignment_and_safety_gate():
    mod = _load("02_expert.py")
    res = mod.run_expert()
    assert isinstance(res, dict)
    assert res["preference_pairs_count"] == 4
    assert res["dpo"]["preference_acc"] == 1.0
    assert res["orpo"]["total_loss"] > 0.0
    assert abs(res["grpo"]["adv_mean"]) < 1e-4
    assert abs(res["grpo"]["adv_std"] - 1.0) < 1e-3
    assert res["safety_accuracy"] == 1.0
    assert Path(res["output_path"]).name == "ch03_alignment_safety.json"
    assert Path(res["output_path"]).exists()
