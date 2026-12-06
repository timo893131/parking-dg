"""表③ 增強：形狀/幾何不變、可重現、插入點在 close_mosaic 後仍存在、與表② 擾動隔離。"""
from __future__ import annotations

import ast
import random
from pathlib import Path

import numpy as np
import pytest

from src import augment

REPO = Path(__file__).resolve().parent.parent


def _img(seed=0):
    return np.random.default_rng(seed).integers(0, 255, (320, 480, 3), dtype=np.uint8)


@pytest.mark.parametrize("name", list(augment.PRESETS))
def test_physaug_shape_dtype_and_reproducible(name):
    outs = []
    for _ in range(2):
        random.seed(123)
        outs.append(augment.physaug(_img(), augment.PRESETS[name]))
    assert outs[0].shape == (320, 480, 3) and outs[0].dtype == np.uint8
    assert np.array_equal(outs[0], outs[1])


def test_ops_change_pixels_in_expected_direction():
    im = np.full((64, 64, 3), 128, np.uint8)
    assert augment.exposure(im, 2.0, 1.0).mean() < 128      # gamma>1 變暗
    assert augment.exposure(im, 0.5, 1.0).mean() > 128      # gamma<1 變亮
    edge = np.zeros((64, 64, 3), np.uint8); edge[:, 32:] = 255
    assert np.abs(np.diff(augment.defocus_blur(edge, 3)[32, :, 0].astype(int))).max() < 255
    assert augment.resolution_loss(_img(), 0.3).shape == (320, 480, 3)
    assert augment.clahe(_img()).shape == (320, 480, 3)


def test_transform_does_not_touch_labels():
    labels = {"img": _img(), "cls": np.array([[0]]), "bboxes": np.array([[0.1, 0.2, 0.3, 0.4]])}
    before = labels["bboxes"].copy()
    random.seed(0)
    out = augment.PhysAug("strong")(labels)
    assert np.array_equal(out["bboxes"], before)


def test_no_albumentations_and_no_heldout_dims_in_training_aug():
    """訓練增強不得重用表② 的實作（albumentations），也不得包含霧/雨/雜訊。"""
    src = (REPO / "src" / "augment.py").read_text(encoding="utf-8")
    tree = ast.parse(src)
    imported = {a.name.split(".")[0] for n in ast.walk(tree) if isinstance(n, ast.Import) for a in n.names}
    imported |= {(n.module or "").split(".")[0] for n in ast.walk(tree) if isinstance(n, ast.ImportFrom)
                 if not n.module.startswith("src.perturb")}
    assert "albumentations" not in imported
    for preset in augment.PRESETS.values():
        assert not {"fog", "rain", "noise", "sensor_noise"} & set(preset)


def test_inserted_before_format_and_survives_close_mosaic(synth_ds):
    pytest.importorskip("ultralytics")
    from types import SimpleNamespace

    from ultralytics.cfg import get_cfg
    from ultralytics.data.build import build_yolo_dataset

    hyp = get_cfg()
    hyp.imgsz = 320
    data = {"names": {0: "plate"}, "nc": 1, "channels": 3}
    ds = build_yolo_dataset(hyp, str(synth_ds / "images" / "train"), 4, data, mode="train")
    augment.attach(ds, hyp, "v1", True)
    names = [type(t).__name__ for t in ds.transforms.transforms]
    assert names[-3:] == ["PhysAug", "Clahe", "Format"], names
    ds.close_mosaic(hyp)
    names = [type(t).__name__ for t in ds.transforms.transforms]
    assert names[-3:] == ["PhysAug", "Clahe", "Format"], names
    item = ds[0]
    assert item["img"].shape[0] == 3


def test_failure_classify_rules():
    from src.failure_analysis import classify

    gt = np.array([100, 100, 200, 140], float)
    assert classify(gt, np.zeros((0, 4)))["cat"] == "miss"
    assert classify(gt, np.array([[100, 100, 200, 140]], float))["cat"] == "ok"
    r = classify(gt, np.array([[100, 100, 160, 140], [400, 400, 450, 420]], float))
    assert r["cat"] == "loc" and r["n_fp"] == 1
