"""測試端擾動：表② 用的五維退化，刻意用第三方標準庫 albumentations 實作，
不是本專案（碩論）自己設計的 DDA 模組。

這個區分是刻意的（見 PROJECT_PLAN.md §0.1 v1.2 變更）：訓練不動，只在測試時
對 val 集套用擾動、拿已訓練好的 baseline 權重去評估掉分多少。用第三方套件
的好處是，面試被問「這個擾動強度是不是你自己調到對自己有利」，可以誠實回答
「不是，是標準庫的參數，我沒動過核心邏輯」。

五維對應論文的霧/雨/低光/運動模糊/感測器雜訊，每維三個強度 L1/L2/L3，只做
像素級變換，不動邊界框幾何（跟 src/dda/ 未來要做的訓練期 DDA 一樣的原則，
但這裡的參數表完全獨立，不共用）。
"""
from __future__ import annotations

import random
from pathlib import Path

import numpy as np

DIMENSIONS = ["fog", "rain", "lowlight", "motion_blur", "sensor_noise"]
LEVELS = ["L1", "L2", "L3"]

# 每個 (維度, 強度) 的 albumentations 參數。刻意保留原生預設語意，只調範圍。
_PRESETS = {
    "fog": {
        "L1": {"fog_coef_range": (0.15, 0.25), "alpha_coef": 0.08},
        "L2": {"fog_coef_range": (0.35, 0.45), "alpha_coef": 0.1},
        "L3": {"fog_coef_range": (0.55, 0.70), "alpha_coef": 0.12},
    },
    "rain": {
        "L1": {"rain_type": "drizzle", "brightness_coefficient": 0.9, "blur_value": 3, "drop_width": 1},
        "L2": {"rain_type": "default", "brightness_coefficient": 0.8, "blur_value": 5, "drop_width": 1},
        "L3": {"rain_type": "heavy", "brightness_coefficient": 0.7, "blur_value": 7, "drop_width": 2},
    },
    "lowlight": {
        "L1": {"brightness_limit": (-0.30, -0.20), "contrast_limit": (-0.15, -0.05)},
        "L2": {"brightness_limit": (-0.50, -0.40), "contrast_limit": (-0.25, -0.15)},
        "L3": {"brightness_limit": (-0.70, -0.60), "contrast_limit": (-0.35, -0.25)},
    },
    "motion_blur": {
        "L1": {"blur_limit": (3, 5)},
        "L2": {"blur_limit": (7, 9)},
        "L3": {"blur_limit": (11, 15)},
    },
    "sensor_noise": {
        "L1": {"std_range": (0.04, 0.08)},
        "L2": {"std_range": (0.12, 0.18)},
        "L3": {"std_range": (0.25, 0.35)},
    },
}


def build_transform(dim: str, level: str):
    """建立指定維度/強度的 albumentations transform，p=1（每張都套用，不是隨機取樣）。"""
    import albumentations as A

    if dim not in _PRESETS or level not in _PRESETS[dim]:
        raise ValueError(f"未知的 (dim, level): ({dim}, {level})")
    params = _PRESETS[dim][level]

    if dim == "fog":
        return A.RandomFog(p=1.0, **params)
    if dim == "rain":
        return A.RandomRain(p=1.0, **params)
    if dim == "lowlight":
        return A.RandomBrightnessContrast(p=1.0, **params)
    if dim == "motion_blur":
        return A.MotionBlur(p=1.0, **params)
    if dim == "sensor_noise":
        return A.GaussNoise(p=1.0, **params)
    raise ValueError(dim)


_FOG_WORK_MAXSIDE = 400  # RandomFog 的粒子模擬耗時隨面積線性增加，全解析度單張約 3-9s，
                          # 2000 張 x 3 強度會跑數小時，所以先縮小到這個邊長再套用、算完再放大回去


def _apply_transform(transform, dim: str, im):
    """套用 transform；fog 專用降/升取樣加速（見上方常數說明），其他維度原尺寸直接套用。"""
    import cv2

    if dim != "fog":
        return transform(image=im)["image"]

    h, w = im.shape[:2]
    scale = min(1.0, _FOG_WORK_MAXSIDE / max(h, w))
    if scale >= 1.0:
        return transform(image=im)["image"]
    small = cv2.resize(im, (max(1, int(w * scale)), max(1, int(h * scale))), interpolation=cv2.INTER_AREA)
    small_out = transform(image=small)["image"]
    return cv2.resize(small_out, (w, h), interpolation=cv2.INTER_LINEAR)


def apply_split(
    src_images: Path,
    src_labels: Path,
    dim: str,
    level: str,
    out_root: Path,
    seed: int = 0,
    n_images: int | None = None,
) -> str:
    """對一個 split 的所有圖片套用擾動，輸出到 out_root/images/<name>、
    label 直接複製（像素級擾動不動幾何，label 內容完全不變）。回傳輸出的 split 名稱。

    n_images：只取排序後前 N 張（可重現的固定子集），表② 是輔助性的擾動曲線，
    不需要跟表① 一樣用滿 2000 張 val，用小一點的子集把 15 種組合的總時間控制住。
    """
    import cv2

    random.seed(seed)
    np.random.seed(seed)
    transform = build_transform(dim, level)

    name = f"pert_{dim}_{level}"
    out_img_dir = out_root / "images" / name
    out_lbl_dir = out_root / "labels" / name
    out_img_dir.mkdir(parents=True, exist_ok=True)
    out_lbl_dir.mkdir(parents=True, exist_ok=True)

    srcs = sorted(src_images.glob("*.jpg"))
    if n_images is not None:
        srcs = srcs[:n_images]

    n = 0
    for src in srcs:
        im = cv2.imread(str(src))
        if im is None:
            continue
        out = _apply_transform(transform, dim, im)
        cv2.imwrite(str(out_img_dir / src.name), out)

        lbl = src_labels / f"{src.stem}.txt"
        if lbl.exists():
            (out_lbl_dir / lbl.name).write_text(lbl.read_text(encoding="utf-8"), encoding="utf-8")
        n += 1

    if n == 0:
        raise SystemExit(f"{src_images} 底下沒有任何 .jpg，無法套用擾動")
    return name


def materialize_identity(src_images: Path, src_labels: Path, out_root: Path,
                          n_images: int | None = None) -> str:
    """複製（不擾動）與 apply_split 完全相同的前 n_images 張圖片＋label，
    當表② 的「L0 無擾動」基準。用途：確保 L0 跟 15 組擾動用的是同一批圖片，
    而不是借用另一個 split（例如表①的 test_base）的整體數字當替代值——
    後者理論上該接近，但從未被實測驗證過。"""
    import shutil

    name = "pert_none_L0"
    out_img_dir = out_root / "images" / name
    out_lbl_dir = out_root / "labels" / name
    out_img_dir.mkdir(parents=True, exist_ok=True)
    out_lbl_dir.mkdir(parents=True, exist_ok=True)

    srcs = sorted(src_images.glob("*.jpg"))
    if n_images is not None:
        srcs = srcs[:n_images]

    n = 0
    for src in srcs:
        shutil.copy2(src, out_img_dir / src.name)
        lbl = src_labels / f"{src.stem}.txt"
        if lbl.exists():
            shutil.copy2(lbl, out_lbl_dir / lbl.name)
        n += 1

    if n == 0:
        raise SystemExit(f"{src_images} 底下沒有任何 .jpg，無法建立 L0 基準")
    return name
