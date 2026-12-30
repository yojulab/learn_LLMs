"""Tests for ch01_classic_full_ft_forgetting_sync."""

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


def test_beginner_vram_and_filter_bypass():
    mod = _load("01_beginner.py")
    res = mod.run_beginner()
    assert isinstance(res, dict)
    assert res["vram_7b"]["total_gb"] > 100.0
    assert res["fits_24gb_gpu"] is False
    assert res["direct_blocked"] is True
    assert res["bypassed_with_space"] is False


def test_expert_forgetting_and_idle_ratio():
    mod = _load("02_expert.py")
    res = mod.run_expert()
    assert isinstance(res, dict)
    assert res["forgetting"]["task_a_mse_after_overwrite"] > res["forgetting"]["task_a_mse_before"] * 5.0
    assert res["bradley_terry_rm"]["aligned"]["loss"] < res["bradley_terry_rm"]["untrained"]["loss"]
    assert res["bradley_terry_rm"]["aligned"]["pairwise_acc"] == 1.0
    assert res["clipped_ppo"]["clipped_fraction"] > 0.0
    assert res["sync_decode"]["gpu_idle_ratio"] > 0.5
    assert res["rule_filter_recall"] < 1.0
    assert Path(res["output_path"]).name == "ch01_classic_ft_rlhf.json"
    assert Path(res["output_path"]).exists()
