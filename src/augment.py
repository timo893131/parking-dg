"""表③ 的訓練期增強與輸入前處理。

## 為什麼是這些操作（對應表① 掉最多的真實子集，看 mAP@0.5:0.95）
| 表①子集 | baseline mAP@0.5:0.95 | 成因 | 對應操作 |
|---|---:|---|---|
| DB（過亮／過暗／不均勻光）| 0.478 | 曝光與光照不均 | `exposure`（gamma 曲線 + 對比壓縮）、`uneven_light`（空間漸層增益） |
| FN（過遠／過近）| 0.532 | 車牌像素太少 → 細節遺失 | `resolution`（先縮小再放大，模擬遠距低解析） |
| Blur（模糊）| 0.571 | 失焦、手震 | `blur`（圓盤失焦核或任意角度線性運動核） |

## 跟表② 測試擾動的隔離（避免評估洩漏，見 reports/audit_2026-08-25.md 第 7 項）
表② 用第三方 `albumentations`（src/perturb.py）。這裡**不 import albumentations**，全部自己用
numpy/cv2 寫，而且：
- **完全不做** 霧、雨、高斯感測器雜訊 → 表② 的 fog / rain / sensor_noise 是訓練時沒看過的維度
- 表② lowlight 是 albumentations 的**線性**亮度/對比平移；這裡是 **gamma 非線性曲線**，參數空間不同
- 表② motion_blur 是 albumentations 的 MotionBlur（核大小 3–15）；這裡運動核長度上限 9（strong 為 13），
  而且一半機率改用圓盤失焦核
- 真正的主要評估是 CCPD 的**真實**子集（DB/FN/Blur/Challenge/Weather…），不是任何合成擾動
完整差異表見 reports/table3_robustness.md「增強與測試擾動的差異」一節（由 `describe_presets()` 產生）。

## 插入位置
兩種東西都插在 ultralytics transform 管線的「最後一步（Format）之前」，也就是作用在
**最終的 640×640 網路輸入**上（訓練時是 mosaic/affine 之後，驗證時是 letterbox 之後）：
- `PhysAug`：只在訓練（augment=True）時加
- `Clahe`：訓練與驗證都加（它是前處理，不是增強；train/test 必須一致）
插入點用 dataset 子類別的 `build_transforms` 實作，所以 ultralytics 在最後 10 個 epoch
`close_mosaic` 重建 transforms 時也不會被洗掉。
"""
from __future__ import annotations

import math
import random

import cv2
import numpy as np

# --------------------------------------------------------------------------- #
# 參數表。strong 只放大強度與機率，操作種類完全相同（表③ 一次只改一個因素）。
# --------------------------------------------------------------------------- #
PRESETS: dict[str, dict] = {
    "v1": {
        "p": 0.5,               # 每張圖套用 PhysAug 的機率；套用時下面各操作再各自擲骰
        "exposure": {"p": 0.6, "gamma": (0.5, 2.2), "contrast": (0.7, 1.0)},
        "uneven_light": {"p": 0.3, "gain": (0.45, 1.0)},
        "blur": {"p": 0.4, "defocus_r": (1, 3), "motion_len": (3, 9)},
        "resolution": {"p": 0.3, "scale": (0.4, 0.8)},
    },
    "strong": {
        "p": 0.8,
        "exposure": {"p": 0.8, "gamma": (0.35, 3.0), "contrast": (0.5, 1.0)},
        "uneven_light": {"p": 0.5, "gain": (0.25, 1.0)},
        "blur": {"p": 0.6, "defocus_r": (1, 5), "motion_len": (3, 13)},
        "resolution": {"p": 0.5, "scale": (0.25, 0.8)},
    },
}

CLAHE_PARAMS = {"clip_limit": 2.0, "tile_grid": (8, 8)}


# --------------------------------------------------------------------------- #
# 像素操作（都只改像素，不動幾何 → bbox 不變）
# --------------------------------------------------------------------------- #
def _loguniform(lo: float, hi: float) -> float:
    return math.exp(random.uniform(math.log(lo), math.log(hi)))


def exposure(img: np.ndarray, gamma: float, contrast: float) -> np.ndarray:
    """gamma > 1 變暗、< 1 變亮（過曝），再對平均值做對比壓縮。"""
    lut = np.clip(((np.arange(256) / 255.0) ** gamma) * 255.0, 0, 255).astype(np.uint8)
    out = cv2.LUT(img, lut).astype(np.float32)
    mean = out.mean()
    out = (out - mean) * contrast + mean
    return np.clip(out, 0, 255).astype(np.uint8)


def uneven_light(img: np.ndarray, min_gain: float) -> np.ndarray:
    """單一方向的線性光照漸層（例如路燈只照到畫面一側），增益在 [min_gain, 1]。"""
    h, w = img.shape[:2]
    theta = random.uniform(0, 2 * math.pi)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    proj = (xx - w / 2) * math.cos(theta) + (yy - h / 2) * math.sin(theta)
    proj = (proj - proj.min()) / max(float(np.ptp(proj)), 1e-6)
    gain = min_gain + (1.0 - min_gain) * proj
    return np.clip(img.astype(np.float32) * gain[..., None], 0, 255).astype(np.uint8)


def defocus_blur(img: np.ndarray, radius: int) -> np.ndarray:
    k = 2 * radius + 1
    kernel = np.zeros((k, k), np.float32)
    cv2.circle(kernel, (radius, radius), radius, 1.0, -1)
    return cv2.filter2D(img, -1, kernel / kernel.sum())


def motion_blur(img: np.ndarray, length: int, angle_deg: float) -> np.ndarray:
    k = max(3, length | 1)
    kernel = np.zeros((k, k), np.float32)
    kernel[k // 2, :] = 1.0
    rot = cv2.getRotationMatrix2D((k / 2 - 0.5, k / 2 - 0.5), angle_deg, 1.0)
    kernel = cv2.warpAffine(kernel, rot, (k, k))
    s = kernel.sum()
    return cv2.filter2D(img, -1, kernel / s) if s > 0 else img


def resolution_loss(img: np.ndarray, scale: float) -> np.ndarray:
    h, w = img.shape[:2]
    small = cv2.resize(img, (max(8, int(w * scale)), max(8, int(h * scale))), interpolation=cv2.INTER_AREA)
    return cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR)


def clahe(img: np.ndarray) -> np.ndarray:
    """低光／不均勻光的前處理：只在 LAB 的 L 通道做 CLAHE（Zuiderveld 1994），色彩不變。"""
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    op = cv2.createCLAHE(clipLimit=CLAHE_PARAMS["clip_limit"], tileGridSize=CLAHE_PARAMS["tile_grid"])
    lab[..., 0] = op.apply(lab[..., 0])
    return cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)


def physaug(img: np.ndarray, preset: dict) -> np.ndarray:
    """依固定物理順序套用：光照（曝光 → 不均勻光）→ 光學（模糊）→ 取樣（解析度）。"""
    if random.random() >= preset["p"]:
        return img
    e, u, b, r = preset["exposure"], preset["uneven_light"], preset["blur"], preset["resolution"]
    if random.random() < e["p"]:
        img = exposure(img, _loguniform(*e["gamma"]), random.uniform(*e["contrast"]))
    if random.random() < u["p"]:
        img = uneven_light(img, random.uniform(*u["gain"]))
    if random.random() < b["p"]:
        if random.random() < 0.5:
            img = defocus_blur(img, random.randint(*b["defocus_r"]))
        else:
            img = motion_blur(img, random.randint(*b["motion_len"]), random.uniform(0, 180))
    if random.random() < r["p"]:
        img = resolution_loss(img, random.uniform(*r["scale"]))
    return img


# --------------------------------------------------------------------------- #
# 接進 ultralytics
# --------------------------------------------------------------------------- #
class PhysAug:
    """ultralytics transform 介面：吃 labels dict、改 labels['img']。"""

    def __init__(self, preset_name: str):
        self.name = preset_name
        self.preset = PRESETS[preset_name]

    def __call__(self, labels: dict) -> dict:
        labels["img"] = np.ascontiguousarray(physaug(labels["img"], self.preset))
        return labels


class Clahe:
    def __call__(self, labels: dict) -> dict:
        labels["img"] = np.ascontiguousarray(clahe(labels["img"]))
        return labels


try:  # ultralytics 是硬依賴；包在 try 只是讓純像素函式（測試、文件產生）不必載入 torch
    from ultralytics.data.dataset import YOLODataset as _YOLODataset
except ImportError:  # pragma: no cover
    _YOLODataset = object


class InputTransformYOLODataset(_YOLODataset):
    """在 Format 之前插入額外 transform。定義在模組層級，DataLoader 用 spawn 時才 pickle 得動。"""

    physaug_preset: str | None = None
    use_clahe: bool = False

    def build_transforms(self, hyp=None):
        t = super().build_transforms(hyp)
        extra = []
        if self.augment and self.physaug_preset:
            extra.append(PhysAug(self.physaug_preset))
        if self.use_clahe:
            extra.append(Clahe())   # 增強之後做 CLAHE：模擬「相機拍到退化影像 → 前處理 → 模型」
        for x in extra:
            t.insert(len(t.transforms) - 1, x)
        return t


def attach(dataset, hyp, physaug_preset: str | None, use_clahe: bool):
    """把現成的 YOLODataset 換成會插入額外 transform 的子類別，並重建 transforms。"""
    if not physaug_preset and not use_clahe:
        return dataset
    dataset.__class__ = InputTransformYOLODataset
    dataset.physaug_preset = physaug_preset
    dataset.use_clahe = use_clahe
    dataset.transforms = dataset.build_transforms(hyp=hyp)
    return dataset


def make_trainer(physaug_preset: str | None, use_clahe: bool):
    """回傳 DetectionTrainer 子類別；兩者皆空時回 None（= 跟 baseline 完全相同的預設 trainer）。"""
    if not physaug_preset and not use_clahe:
        return None
    if physaug_preset and physaug_preset not in PRESETS:
        raise ValueError(f"未知的 physaug preset: {physaug_preset}，可用：{list(PRESETS)}")
    from ultralytics.models.yolo.detect import DetectionTrainer

    class InputTransformTrainer(DetectionTrainer):
        def build_dataset(self, img_path, mode="train", batch=None):
            ds = super().build_dataset(img_path, mode, batch)
            return attach(ds, self.args, physaug_preset if mode == "train" else None, use_clahe)

    return InputTransformTrainer


def make_validator(use_clahe: bool):
    """獨立評估用的 validator；use_clahe=False 時回 None（= ultralytics 預設）。"""
    if not use_clahe:
        return None
    from ultralytics.models.yolo.detect import DetectionValidator

    class ClaheValidator(DetectionValidator):
        def build_dataset(self, img_path, mode="val", batch=None):
            ds = super().build_dataset(img_path, mode, batch)
            return attach(ds, self.args, None, True)

    return ClaheValidator


def letterbox_clahe(img: np.ndarray, imgsz: int = 640) -> np.ndarray:
    """推論用（predict / 風險預檢 / demo / 部署量測）：先 letterbox 到 imgsz 再 CLAHE，
    跟訓練與 model.val() 時「對最終網路輸入做 CLAHE」的順序一致。之後再丟給 predict 時
    ultralytics 的 letterbox 是 no-op（尺寸已符合）。"""
    from ultralytics.data.augment import LetterBox

    lb = LetterBox(new_shape=(imgsz, imgsz), auto=False, scaleup=False)
    return clahe(lb(image=img))


def describe_presets() -> list[str]:
    """產生「訓練增強 vs 表② 測試擾動」差異表的 markdown 列，寫進表③ 報告。"""
    from src.perturb import _PRESETS as P2

    v1, st = PRESETS["v1"], PRESETS["strong"]
    rows = [
        "| 面向 | 表② 測試擾動（`src/perturb.py`） | 表③ 訓練增強 v1 | 表③ 訓練增強 strong |",
        "|---|---|---|---|",
        "| 實作 | 第三方 albumentations | 自寫 numpy/cv2（不 import albumentations） | 同 v1 |",
        f"| 暗化／曝光 | 線性亮度 {P2['lowlight']['L1']['brightness_limit']}…{P2['lowlight']['L3']['brightness_limit']}、"
        f"對比 {P2['lowlight']['L3']['contrast_limit']} | gamma {v1['exposure']['gamma']}（含過曝）、對比×{v1['exposure']['contrast']} | "
        f"gamma {st['exposure']['gamma']}、對比×{st['exposure']['contrast']} |",
        f"| 不均勻光 | 無 | 線性漸層增益 {v1['uneven_light']['gain']} | {st['uneven_light']['gain']} |",
        f"| 運動模糊 | MotionBlur 核 {P2['motion_blur']['L1']['blur_limit']}…{P2['motion_blur']['L3']['blur_limit']} | "
        f"線性核長 {v1['blur']['motion_len']}（50%），否則圓盤失焦半徑 {v1['blur']['defocus_r']} | "
        f"核長 {st['blur']['motion_len']}、失焦半徑 {st['blur']['defocus_r']} |",
        f"| 解析度 | 無 | 縮放 {v1['resolution']['scale']} 再放大 | {st['resolution']['scale']} |",
        "| 霧 / 雨 / 感測器雜訊 | 有（L1–L3） | **無（刻意保留為未見過的維度）** | **無** |",
        f"| 套用機率 | 每張 100% | 每張 {v1['p']:.0%}，各操作再各自擲骰 | {st['p']:.0%} |",
        "",
        "**誠實說明仍有的重疊**：運動模糊這個「概念」兩邊都有，訓練核長範圍也跟表② L1/L2 的核大小部分重疊"
        "（實作不同：自寫旋轉線性核 vs albumentations MotionBlur）。所以表③ 在**表② 運動模糊與低光**上的改善"
        "可能部分來自「訓練時看過類似退化」，不能當作泛化的證據；泛化要看**真實子集**與**霧/雨/雜訊**這三個未見過的維度。"
        "但即使是雨與雜訊，訓練增強裡的失焦模糊與降解析度屬於低通類操作，本身就可能讓模型對高頻雜訊更不敏感，"
        "所以這兩個維度的改善也只能說是「沒有直接訓練過」，不能直接解讀成泛化到全新的退化。",
        "",
        "所有設定都同樣帶有 ultralytics 預設增強（mosaic、HSV、翻轉）。安裝 albumentations 時 ultralytics 還會自動加入"
        "Blur/MedianBlur/ToGray/CLAHE（各 p=0.01）：三個新設定的訓練環境有 albumentations；baseline 訓練時的 meta.json "
        "沒有記錄 albumentations 版本，**無法證明 baseline 也有這組增強**（見「訓練環境差異」）。",
    ]
    return rows
