"""Gradio demo 的推論函式（不啟動伺服器）。"""
from __future__ import annotations

import pytest

pytestmark = pytest.mark.slow


def test_run_returns_gallery_and_report(synth_ds):
    pytest.importorskip("ultralytics")
    import app

    files = [str(p) for p in sorted((synth_ds / "images" / "test_db").glob("*.jpg"))[:4]]
    gallery, md = app.run(files)
    assert len(gallery) == 4
    assert "場域風險預檢" in md and "conf_mean" in md
    # repo 裡沒有表⑤ 結果時，必須明講不給等級，而不是隨便給一個
    if not app.CALIB.exists():
        assert "不給" in md


def test_ui_builds():
    pytest.importorskip("gradio")
    import app

    assert app.build_ui() is not None
