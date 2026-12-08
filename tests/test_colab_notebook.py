"""實際執行 notebooks/colab_runner.ipynb（PDG_LOCAL_TEST=1：合成資料、CPU、不掛 Drive、不 clone）。

目的：證明 notebook 每一格真的能跑，不是只有「看起來」能跑。
在 repo 的一份拷貝上執行，不會污染工作目錄的 results/ reports/。
"""
from __future__ import annotations

import os
import shutil
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parent.parent
NB = REPO / "notebooks" / "colab_runner.ipynb"

pytestmark = pytest.mark.slow


def test_notebook_runs_end_to_end(tmp_path):
    nbformat = pytest.importorskip("nbformat")
    nbclient = pytest.importorskip("nbclient")
    pytest.importorskip("ultralytics")

    repo_copy = tmp_path / "repo"
    def ignore(d, names):
        top = Path(d) == REPO
        skip = {"__pycache__", ".pytest_cache"}
        if top:
            skip |= {"workspace", "data"}   # 只略過根目錄的資料夾，src/data 要保留
            skip |= {n for n in names if n.startswith(("colab_state", "kaggle_state"))}   # 本機下載的 VM 狀態，不屬於 repo
        if Path(d) == REPO / "runs":
            skip |= {n for n in names if n != "baseline"}
        # 正式的表③ 與失敗分析結果依賴 runs/ 裡的正式模型（上面已略過）；模擬「還沒跑過」的狀態，
        # 否則 render 會從正式結果選出 smoke 環境裡不存在的最佳設定
        if Path(d) == REPO / "results":
            skip |= {"table3", "failure"}
        return [n for n in names if n in skip]

    shutil.copytree(REPO, repo_copy, symlinks=True, ignore=ignore)
    env = {"PDG_LOCAL_TEST": "1", "PDG_WORK": str(tmp_path / "work"), "PDG_REPO": str(repo_copy)}
    (tmp_path / "work").mkdir()
    old = {k: os.environ.get(k) for k in env}
    os.environ.update(env)
    try:
        nb = nbformat.read(NB, as_version=4)
        client = nbclient.NotebookClient(nb, timeout=1800, kernel_name="python3",
                                         resources={"metadata": {"path": str(repo_copy)}})
        client.execute()
    finally:
        for k, v in old.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v

    zips = list((tmp_path / "work" / "drive" / "parking-dg" / "zips").glob("*.zip"))
    assert len(zips) == 1
    import zipfile
    names = zipfile.ZipFile(zips[0]).namelist()
    assert "runs/baseline/weights/best.pt" in names
    assert any(n.startswith("results/smoke_colabcheck_eval.json") for n in names)
    assert any(n == "results/smoke_degradation.json" for n in names)
    # 表③：baseline、測試端 CLAHE、一個訓練設定都有評估，報告與失敗分析都產出
    for n in ("results/table3/baseline.json", "results/table3/baseline_testclahe.json",
              "results/table3/smoke_physaug.json", "results/table3/summary.json",
              "reports/table3_robustness.md", "reports/failure_analysis.md",
              "runs/smoke_physaug/weights/best.pt", "runs/smoke_physaug/meta.json",
              "results/edge/baseline_cpu_colab.json", "results/edge/smoke_physaug_cpu_colab.json",
              "reports/table4_edge.md",
              "results/smoke_site_risk.json", "results/smoke_site_risk_ref.npz", "reports/smoke_table5.md",
              "results/risk_check_example.json", "reports/risk_check_example.txt"):
        assert n in names, n
