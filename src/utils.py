"""共用工具：config 載入、seed、device 偵測、環境記錄。"""
from __future__ import annotations

import json
import os
import random
import subprocess
import sys
from pathlib import Path
from typing import Any

import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent


# --------------------------------------------------------------------------- #
# Config
# --------------------------------------------------------------------------- #
def load_config(path: str | Path) -> dict[str, Any]:
    """載入 yaml config，支援 `_base_` 單層繼承。子檔覆寫父檔的同名鍵。"""
    path = Path(path)
    with open(path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f) or {}

    base_name = cfg.pop("_base_", None)
    if base_name:
        base_cfg = load_config(path.parent / base_name)
        base_cfg.update(cfg)
        cfg = base_cfg

    return cfg


# --------------------------------------------------------------------------- #
# Reproducibility
# --------------------------------------------------------------------------- #
def set_seed(seed: int) -> None:
    """設定所有隨機源。torch 為選擇性 import，讓資料處理腳本不必安裝 torch。"""
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    try:
        import numpy as np

        np.random.seed(seed)
    except ImportError:
        pass
    try:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass


# --------------------------------------------------------------------------- #
# Device
# --------------------------------------------------------------------------- #
def pick_device(requested: str | None = None) -> str:
    """回傳 ultralytics 認得的 device 字串。cuda > mps > cpu。"""
    if requested and requested != "auto":
        return requested
    try:
        import torch
    except ImportError:
        return "cpu"

    if torch.cuda.is_available():
        return "0"
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


# --------------------------------------------------------------------------- #
# Provenance
# --------------------------------------------------------------------------- #
def git_hash() -> str:
    try:
        out = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
            timeout=5,
        )
        return out.stdout.strip() or "unknown"
    except Exception:
        return "unknown"


def env_info() -> dict[str, Any]:
    info: dict[str, Any] = {
        "python": sys.version.split()[0],
        "platform": sys.platform,
        "git_hash": git_hash(),
    }
    try:
        import torch

        info["torch"] = torch.__version__
        info["cuda_available"] = torch.cuda.is_available()
        if torch.cuda.is_available():
            info["gpu"] = torch.cuda.get_device_name(0)
        mps = getattr(torch.backends, "mps", None)
        info["mps_available"] = bool(mps and mps.is_available())
    except ImportError:
        pass
    try:
        import ultralytics

        info["ultralytics"] = ultralytics.__version__
    except ImportError:
        pass
    # 表② 的擾動結果會隨這幾個套件的實作而變（見 reports/table2_degradation.md 的再現性一節），一併記錄
    for mod, key in (("albumentations", "albumentations"), ("cv2", "opencv"), ("numpy", "numpy")):
        try:
            info[key] = __import__(mod).__version__
        except ImportError:
            pass
    return info


def write_meta(out_dir: str | Path, cfg: dict[str, Any], extra: dict | None = None) -> Path:
    """把 config 快照與環境資訊寫入 meta.json，確保每次執行都可追溯。"""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    meta = {"config": cfg, "env": env_info()}
    if extra:
        meta.update(extra)
    p = out_dir / "meta.json"
    p.write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    return p


# --------------------------------------------------------------------------- #
# Plot
# --------------------------------------------------------------------------- #
CJK_FONTS = ["Heiti TC", "Songti TC", "Arial Unicode MS",       # macOS
             "Noto Sans CJK TC", "Noto Sans CJK JP",             # Linux / Colab（apt fonts-noto-cjk）
             "DejaVu Sans"]


def setup_plot_fonts() -> None:
    """中文圖表字型。Colab/Linux 需先 apt install fonts-noto-cjk（notebook Cell 3 已處理），
    否則中文會變成方框。"""
    import matplotlib.pyplot as plt

    plt.rcParams["font.size"] = 12
    plt.rcParams["font.sans-serif"] = CJK_FONTS
    plt.rcParams["axes.unicode_minus"] = False
