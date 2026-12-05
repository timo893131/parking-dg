"""資料層：manifest 逐檔重建、健檢的洩漏分級。"""
from __future__ import annotations

import json
import shutil

from src.data.ccpd_to_yolo import parse_ccpd_name, split_source, to_yolo_line
from src.data.sanity import check
from tests.conftest import run


def test_parse_and_yolo_line():
    box = parse_ccpd_name("025-95_113-154&383_386&473-386&473_177&454_154&383_363&402-0_0_22_27_27_33_16-37-15.jpg")
    assert box == (154, 383, 386, 473)
    line, clipped = to_yolo_line(box, 720, 1160)
    cls, cx, cy, w, h = line.split()
    assert cls == "0" and not clipped
    assert abs(float(cx) - (154 + 386) / 2 / 720) < 1e-6
    assert abs(float(w) - (386 - 154) / 720) < 1e-6


def test_split_source():
    assert split_source("train") == "base"
    assert split_source("test_base") == "base"
    assert split_source("test_db") == "db"


def test_rebuild_from_manifest_is_exact(synth_ccpd, synth_ds, tmp_path):
    out = tmp_path / "rebuilt"
    run(["-m", "src.data.ccpd_to_yolo", "--data-root", str(synth_ccpd), "--out", str(out),
         "--from-manifest", str(synth_ds / "manifest.json")])
    a = json.loads((synth_ds / "manifest.json").read_text())["assigned"]
    b = json.loads((out / "manifest.json").read_text())["assigned"]
    assert a == b
    for split, names in a.items():
        got = sorted(p.name for p in (out / "images" / split).iterdir())
        assert got == sorted(names)
        # label 內容也必須逐位元相同
        for n in names[:3]:
            stem = n[:-4]
            assert (out / "labels" / split / f"{stem}.txt").read_text() == \
                   (synth_ds / "labels" / split / f"{stem}.txt").read_text()


def test_rebuild_from_manifest_fails_on_missing(synth_ccpd, synth_ds, tmp_path):
    m = json.loads((synth_ds / "manifest.json").read_text())
    m["assigned"]["val"][0] = "999-90_90-1&1_50&20-x.jpg"
    bad = tmp_path / "bad_manifest.json"
    bad.write_text(json.dumps(m))
    import subprocess, sys
    r = subprocess.run([sys.executable, "-m", "src.data.ccpd_to_yolo", "--data-root", str(synth_ccpd),
                        "--out", str(tmp_path / "x"), "--from-manifest", str(bad)],
                       capture_output=True, text=True)
    assert r.returncode != 0
    assert "找不到" in (r.stdout + r.stderr)


def _manifest_ds(tmp_path, assigned):
    ds = tmp_path / "ds"
    ds.mkdir()
    (ds / "manifest.json").write_text(json.dumps({
        "seed": 0, "assigned": assigned,
        "stats": [{"split": k, "n_images": len(v), "n_boxes": len(v), "n_skipped": 0,
                   "n_clipped": 0, "mean_area_ratio": 0.03} for k, v in assigned.items()],
    }))
    (ds / "labels").mkdir()
    return ds


def test_sanity_test_overlap_is_warning_not_failure(tmp_path):
    ds = _manifest_ds(tmp_path, {"train": ["a"], "val": ["b"], "test_base": ["c"],
                                 "test_db": ["d", "e"], "test_blur": ["e"]})
    report, ok = check(ds)
    assert ok, report
    assert "⚠️" in report and "test_blur" in report


def test_sanity_train_leak_fails(tmp_path):
    ds = _manifest_ds(tmp_path, {"train": ["a", "d"], "val": ["b"], "test_base": ["c"], "test_db": ["d"]})
    report, ok = check(ds)
    assert not ok
    assert "❌" in report
