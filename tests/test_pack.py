"""打包：收對的檔案、拒絕憑證檔。"""
from __future__ import annotations

import json
import zipfile

import pytest

from src import pack_results


def test_collect_and_zip(tmp_path, monkeypatch):
    repo = tmp_path / "repo"
    (repo / "results").mkdir(parents=True)
    (repo / "reports").mkdir()
    (repo / "results" / "x.json").write_text("{}")
    (repo / "reports" / "t.md").write_text("# t")
    runs = tmp_path / "drive_runs" / "exp_a"
    (runs / "weights").mkdir(parents=True)
    (runs / "weights" / "best.pt").write_bytes(b"0")
    (runs / "weights" / "last.pt").write_bytes(b"0")
    (runs / "meta.json").write_text("{}")
    monkeypatch.setattr(pack_results, "REPO_ROOT", repo)

    items = pack_results.collect([repo / "runs", tmp_path / "drive_runs"], None)
    arcs = {a for _, a in items}
    assert {"results/x.json", "reports/t.md", "runs/exp_a/weights/best.pt", "runs/exp_a/meta.json"} <= arcs
    assert "runs/exp_a/weights/last.pt" not in arcs


def test_refuses_credentials(tmp_path, monkeypatch):
    repo = tmp_path / "repo"
    (repo / "results").mkdir(parents=True)
    (repo / "results" / "kaggle.json").write_text("{}")
    monkeypatch.setattr(pack_results, "REPO_ROOT", repo)
    with pytest.raises(SystemExit):
        pack_results.collect([], None)
