"""共用 fixture：小型合成 CCPD（不需要網路、GPU 或真實 CCPD）。"""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parent.parent


def run(args: list[str], cwd: Path = REPO) -> subprocess.CompletedProcess:
    r = subprocess.run([sys.executable, *args], cwd=cwd, capture_output=True, text=True)
    if r.returncode != 0:
        raise AssertionError(f"{args} 失敗：\n{r.stdout}\n{r.stderr}")
    return r


@pytest.fixture(scope="session")
def synth_ccpd(tmp_path_factory) -> Path:
    root = tmp_path_factory.mktemp("ccpd") / "CCPD2019"
    run(["-m", "src.data.make_synth", "--out", str(root), "--n", "60", "--n-sub", "8"])
    return root.parent


@pytest.fixture(scope="session")
def synth_ds(synth_ccpd, tmp_path_factory) -> Path:
    out = tmp_path_factory.mktemp("ds")
    run(["-m", "src.data.ccpd_to_yolo", "--data-root", str(synth_ccpd), "--out", str(out),
         "--n-train", "30", "--n-val", "10", "--n-test", "8"])
    return out
