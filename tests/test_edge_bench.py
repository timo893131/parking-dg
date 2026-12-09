"""表④：計時統計、渲染（不需 GPU、不需 CCPD）。"""
from __future__ import annotations

import json

from src import edge_bench


def test_time_fn_stats(monkeypatch):
    monkeypatch.setattr(edge_bench, "WARMUP", 2)
    monkeypatch.setattr(edge_bench, "RUNS", 20)
    calls = []
    t = edge_bench.time_fn(lambda: calls.append(1))
    assert len(calls) == 22
    assert t["p50_ms"] <= t["p95_ms"] and t["runs"] == 20 and t["fps"] > 0


def test_render_marks_missing_as_untested(tmp_path):
    d = {"tag": "m", "device": "cpu", "preprocess": None, "env": {"cpu": "X", "cpu_count": 4, "git_hash": "abc"},
         "rows": [{"format": "PyTorch FP32", "threads": 4, "size_mb": 5.0, "p50_ms": 10, "p95_ms": 12, "fps": 100,
                   "note": ""},
                  {"format": "ONNX Runtime INT8（靜態 QDQ）", "threads": 4, "size_mb": 3.0, "p50_ms": 5, "p95_ms": 6,
                   "fps": 200, "note": ""}]}
    (tmp_path / "m_cpu.json").write_text(json.dumps(d))
    rep = tmp_path / "t4.md"

    class A:
        results, report = str(tmp_path), str(rep)

    edge_bench.cmd_render(A)
    txt = rep.read_text()
    assert "2.00×" in txt and "未測" in txt
