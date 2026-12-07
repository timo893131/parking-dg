"""Kaggle kernel 入口（由 tools/kaggle_run.sh push）：只做「clone + 執行」，實驗邏輯全在 notebook 與 src/。

輸入（kernel 的 dataset_sources）：
- binh234/ccpd2019：CCPD 原始壓縮檔（notebook Cell 4 用大小驗證）
- <owner>/parking-dg-code：repo.bundle（git bundle，保留 commit hash）、run_config.json、可選的 pdg_state.tgz（續跑）

run_config.json：{"cells": "0-6,8", "train_only": "exp_physaug,exp_physaug_strong"}
輸出：/kaggle/working/pdg_state（checkpoint、results、reports、logs）＋ pdg_state.tgz（下一個 kernel 續跑用）
"""
import json
import os
import subprocess
import sys
from pathlib import Path

INP = Path("/kaggle/input")
WORK = Path("/kaggle/temp")
REPO = WORK / "parking-dg"
OUT = Path("/kaggle/working")


def find_one(name: str) -> Path:
    hits = sorted(INP.rglob(name))
    assert len(hits) == 1, f"/kaggle/input 底下 {name} 應該剛好一個：{hits}"
    return hits[0]


WORK.mkdir(parents=True, exist_ok=True)
cfg = json.loads(find_one("run_config.json").read_text())
print("run_config:", cfg, flush=True)
if not (REPO / ".git").exists():
    subprocess.run(["git", "clone", "-q", str(find_one("repo.bundle")), str(REPO)], check=True)
subprocess.run(["git", "-C", str(REPO), "log", "-1", "--oneline"], check=True)

env = {**os.environ, "PDG_KAGGLE": "1", "PYTHONUNBUFFERED": "1", "MPLBACKEND": "Agg",
       "PDG_TRAIN_ONLY": cfg.get("train_only", "")}
r = subprocess.run([sys.executable, "tools/run_notebook_cells.py", "notebooks/colab_runner.ipynb",
                    "--cells", cfg["cells"]], cwd=REPO, env=env)

# 不論成功與否都打包狀態，下一個 kernel 可以從 last.pt 接續
if (OUT / "pdg_state").exists():
    subprocess.run(["tar", "czf", str(OUT / "pdg_state.tgz"), "-C", str(OUT), "pdg_state"], check=True)
print("runner exit", r.returncode, flush=True)
sys.exit(r.returncode)
