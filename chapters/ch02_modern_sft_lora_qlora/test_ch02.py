"""Tests for ch02_modern_sft_lora_qlora."""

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


def test_beginner_sft_mask_and_lora_zero_init():
    mod = _load("01_beginner.py")
    res = mod.run_beginner()
    assert isinstance(res, dict)
    assert res["masked_tokens"] == 4
    assert res["supervised_tokens"] == 3
    assert res["lora_step0_max_diff"] < 1e-10


def test_expert_lora_equivalence_and_nf4_savings():
    mod = _load("02_expert.py")
    res = mod.run_expert()
    assert isinstance(res, dict)
    assert res["sft_pairs_count"] == 6
    assert res["merge_output_max_diff"] < 1e-10
    assert res["unmerge_weight_max_err"] < 1e-10
    assert res["qlora_nf4"]["nf4_double_quant_bits_per_param"] < res["qlora_nf4"]["nf4_no_dq_bits_per_param"]
    assert res["qlora_nf4"]["compression_vs_fp16"] > 3.5
    assert Path(res["output_path"]).name == "ch02_lora_qlora.json"
    assert Path(res["output_path"]).exists()
