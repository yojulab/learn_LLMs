"""Tests for ch04_modern_awq_pagedattention_serving."""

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


def test_beginner_awq_beats_naive_int4():
    mod = _load("01_beginner.py")
    res = mod.run_beginner()
    assert isinstance(res, dict)
    assert res["awq_improves"] is True
    assert res["error_reduction_pct"] > 0.0


def test_expert_paged_kv_batching_and_fastapi():
    mod = _load("02_expert.py")
    res = mod.run_expert()
    assert isinstance(res, dict)
    assert res["workload_requests"] == 8
    assert res["gguf_q4k"]["bits_per_weight"] == 4.5
    assert res["gguf_q4k"]["compression_vs_fp16"] > 3.4
    assert res["awq"]["awq_rmse"] < res["awq"]["naive_rmse"]
    assert res["paged_kv"]["used_during"] == 6
    assert res["paged_kv"]["used_after_free"] == 3
    assert res["batching"]["speedup_ratio"] > 1.2
    assert res["api_ok"] is True
    assert res["api_status_code"] == 200
    assert res["api_total_tokens"] > 0
    assert Path(res["output_path"]).name == "ch04_serving_metrics.json"
    assert Path(res["output_path"]).exists()
