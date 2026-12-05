# Kaggle 執行手冊

> **2026-12 起主要流程改為 Colab：見 `notebooks/colab_runner.ipynb`。** 本檔保留作為 baseline 訓練與表①②當時的實際執行紀錄，以及 Colab 不可用時的備援。

## 資料集（已用 Kaggle API 確認，2026-08-24）

用 `kaggle datasets list -s CCPD` 搜尋並用 `kaggle datasets metadata` 核對後，推薦：

| 優先 | ref | 大小 | 授權 | 備註 |
|---|---|---|---|---|
| **主要** | `binh234/ccpd2019` | 13.16GB（單一 `CCPD2019.tar.xz`） | CC0-1.0 | 994 下載 / 7 票；description 內附的檔名範例與本 repo `ccpd_to_yolo.py` docstring 完全一致，確認是同一套官方 CCPD2019 |
| 備援 | `hrishirajdevsarmah/ccpd2019` | 同一顆 13.16GB 檔（同 byte size，應是同一份原檔的鏡像） | MIT | usabilityRating 1.0，但只有 269 下載 / 1 票 |

⚠️ **兩者都只是一個沒解壓的 `.tar.xz`，不是預先解壓好的資料夾**。掛載進 `/kaggle/input/` 後看到的只有這一個檔案，`ccpd_to_yolo.py` 的 `find_subset_dirs()` 期待的是已解壓的 `ccpd_base/`、`ccpd_db/`... 資料夾，所以**執行轉換前必須先解壓**（見下方 Cell 3 前的解壓步驟）。

## 設定（每次開 notebook 都要確認）

1. 右側 **Settings → Accelerator → `GPU T4 x2`**
   ⚠️ **不要選 P100**。P100 沒有 Tensor Core，後續 INT8 benchmark 做不出對照。
2. **Internet → On**（要 clone repo 與抓 `yolo11n.pt`）
3. **Add Input → Datasets → 搜尋 `CCPD`**，掛載上表的 `binh234/ccpd2019`，路徑會是 `/kaggle/input/ccpd2019/CCPD2019.tar.xz`
4. 長時間訓練用 **Save Version → Save & Run All (Commit)** 背景執行，關掉瀏覽器也會繼續跑

---

## Cell 1 — 環境與掛載確認

```python
!nvidia-smi --query-gpu=name,memory.total --format=csv
!find /kaggle/input -maxdepth 5
```

確認顯示的是 **Tesla T4**。若是 P100，回設定改掉重開。

**Kaggle 掛載路徑不保證是 `/kaggle/input/<slug>/`**（近期已觀察到 `/kaggle/input/datasets/<owner>/<slug>/...` 這種巢狀格式）。
用上面 `find` 的輸出親眼確認 `CCPD2019.tar.xz` 真的在裡面、而且大小接近 13GB，**不要只看資料夾名稱有沒有出現就當作掛對了**——本次就是掛到一個 20KB 的同名空 dataset 卻沒發現。

---

## Cell 2 — 取得程式碼

```python
from kaggle_secrets import UserSecretsClient
import os

os.environ["GH"] = UserSecretsClient().get_secret("GH_TOKEN")
!git clone -q https://$GH@github.com/timo893131/parking-dg /kaggle/working/repo
%cd /kaggle/working/repo
!pip install -q ultralytics
```

需要先在 **Add-ons → Secrets** 加一個名稱為 `GH_TOKEN`、值是你 GitHub token 的 secret，並勾選讓這個 notebook 存取，這個 cell 才讀得到。

---

## Cell 3a — 解壓 CCPD（約 5–10 分鐘，只需做一次）

`/kaggle/input` 是唯讀掛載，且裡面是**未解壓**的 `.tar.xz`，必須先解壓到有寫入權限的地方。
用 `/kaggle/temp`（暫存空間，額度比 `/kaggle/working` 大，但 session 結束會清空，沒關係，反正資料本來就不該落地保存）：

```python
import glob
import os

matches = glob.glob("/kaggle/input/**/CCPD2019.tar.xz", recursive=True)
assert matches, (
    "找不到 CCPD2019.tar.xz。請確認 Add Input 掛的是 binh234/ccpd2019（13.16GB），"
    "不是同名的其他 dataset，並回頭看 Cell 1 的 find 輸出。"
)
CCPD_TAR = matches[0]
print("找到:", CCPD_TAR, f"({os.path.getsize(CCPD_TAR) / 1e9:.2f} GB)")

os.makedirs("/kaggle/temp/ccpd", exist_ok=True)
!tar -xf {CCPD_TAR} -C /kaggle/temp/ccpd
!ls /kaggle/temp/ccpd          # 應該看到 ccpd_base / ccpd_db / ccpd_fn / ccpd_rotate /
                                # ccpd_tilt / ccpd_weather / ccpd_blur / ccpd_challenge 等資料夾
```

若目錄名稱與 `src/data/ccpd_to_yolo.py` 的 `SUBSET_DIRS` 對不上（例如多一層路徑），
先手動 `!find /kaggle/temp/ccpd -maxdepth 2 -type d` 確認實際結構，再調整 `--data-root`。

## Cell 3b — 轉資料集（約 5–10 分鐘）

```python
CCPD = "/kaggle/temp/ccpd"   # 解壓後的目錄，不是 /kaggle/input 底下的 tar.xz

!python -m src.data.ccpd_to_yolo \
    --data-root {CCPD} \
    --out /kaggle/working/ds \
    --n-train 20000 --n-val 2000 --n-test 2000 --seed 0

!python -m src.data.sanity --ds /kaggle/working/ds --out reports/data_sanity.md
```

**健檢沒過就不要往下跑。** 特別是「跨 split 洩漏檢查」那一節必須是 ✅。

---

## Cell 4 — 訓練（T4 約 2.5–3.5 小時）

```python
!python -m src.train \
    --config configs/exp_baseline.yaml \
    --ds /kaggle/working/ds
```

斷線後重跑同一個 cell 加 `--resume` 即可續訓。

---

## Cell 5 — 跨子集評估（約 20–30 分鐘）

```python
!python -m src.eval \
    --weights runs/baseline/weights/best.pt \
    --ds /kaggle/working/ds \
    --exp baseline --out results/
```

---

## Cell 5b — 跨擾動評估（表②，約 10–20 分鐘）

測試端擾動用第三方 `albumentations`（`src/perturb.py`），**不是**本專案的 DDA，訓練權重完全不變。
只取 val 集前 300 張（固定子集，可重現），5 維 × 3 強度共 15 種組合。「無擾動」的 L0 參考點
在**同一批** val 前 300 張上直接實測（`materialize_identity()`），不是借用表①`test_base`
的整體數字——exp-auditor 2026-08-25 審查曾標記過這點，已修正。

```python
import json

!pip install -q albumentations

# 選用：印出表①的 test_base 當對照，只是查核用，不影響本表的計算
ref_map50 = json.load(open("results/baseline_eval.json"))["rows"][0]["map50"]

!python -m src.eval_degradation \
    --weights runs/baseline/weights/best.pt \
    --ds /kaggle/working/ds \
    --exp baseline --out results/ \
    --n-images 300 \
    --ref-map50 {ref_map50}
```

---

## Cell 5c — 擾動視覺化（選用，約 1 分鐘）

對 1 張 val 圖套用霧/低光/運動模糊三個維度 × L1/L2/L3，跑推論畫框，存成小圖看實際效果
（不是重新算表②的數字，純視覺化）。

```python
import os
import glob
import cv2
from ultralytics import YOLO
from src.perturb import build_transform, _apply_transform

model = YOLO("runs/baseline/weights/best.pt")

img_path = sorted(glob.glob("/kaggle/working/ds/images/val/*.jpg"))[0]
im = cv2.imread(img_path)

out_dir = "/kaggle/working/pert_detections"
os.makedirs(out_dir, exist_ok=True)

r = model.predict(im, imgsz=640, conf=0.25, device=0, verbose=False)[0]
cv2.imwrite(f"{out_dir}/orig.jpg", r.plot())

for dim in ["fog", "lowlight", "motion_blur"]:
    for level in ["L1", "L2", "L3"]:
        tf = build_transform(dim, level)
        pert = _apply_transform(tf, dim, im)
        r = model.predict(pert, imgsz=640, conf=0.25, device=0, verbose=False)[0]
        cv2.imwrite(f"{out_dir}/{dim}_{level}.jpg", r.plot())

!cd /kaggle/working && zip -qr pert_detections.zip pert_detections/
!ls -lh /kaggle/working/pert_detections.zip
```

跑完在右側 **Output** 面板下載 `pert_detections.zip`，貼到本機 repo 根目錄，然後：

```
python -m src.viz_perturbations --src pert_detections/ \
    --out results/figs/baseline_perturbation_grid.png
```

---

## Cell 5d — 場域風險預檢（表⑤，約 10–15 分鐘）

無標註代理指標（conf_mean、conf_entropy），只讀 8 個子集的圖片、完全不讀 labels/，
跟表① 已算出的實際 mAP@0.5 做 Spearman 相關性驗證。

```python
!python -m src.risk \
    --weights runs/baseline/weights/best.pt \
    --ds /kaggle/working/ds \
    --eval-json results/baseline_eval.json \
    --exp baseline --out results/
```

---

## Cell 6 — 打包下載

```python
!cd /kaggle/working/repo && zip -qr /kaggle/working/results.zip \
    results/ reports/ runs/baseline/weights/best.pt runs/baseline/meta.json \
    /kaggle/working/ds/manifest.json
!ls -lh /kaggle/working/results.zip
```

跑完在右側 **Output** 面板下載 `results.zip`，解壓到本機 repo 根目錄，然後 commit。

---

## 額度管理

- 每週約 30 小時 GPU 配額
- 互動 session **用完一定要手動 Stop**，閒置也會扣額度
- 本專案總預算約 15 小時，**務必保留一次完整重跑的餘裕**
- 額度用完 → 轉 Colab T4，但 session 只有約 4 小時，epochs 要砍到 15 並開 `--resume`
