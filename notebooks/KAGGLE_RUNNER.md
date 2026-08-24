# Kaggle 執行手冊

## 設定（每次開 notebook 都要確認）

1. 右側 **Settings → Accelerator → `GPU T4 x2`**
   ⚠️ **不要選 P100**。P100 沒有 Tensor Core，後續 INT8 benchmark 做不出對照。
2. **Internet → On**（要 clone repo 與抓 `yolo11n.pt`）
3. **Add Input → Datasets → 搜尋 `CCPD`**，掛載後路徑會像 `/kaggle/input/ccpd-...`
4. 長時間訓練用 **Save Version → Save & Run All (Commit)** 背景執行，關掉瀏覽器也會繼續跑

---

## Cell 1 — 環境與掛載確認

```python
!nvidia-smi --query-gpu=name,memory.total --format=csv
!ls /kaggle/input/
```

確認顯示的是 **Tesla T4**。若是 P100，回設定改掉重開。

---

## Cell 2 — 取得程式碼

```python
import os
os.environ["GH"] = "ghp_你的_token"      # repo 設 private 就需要；public 可省略
!git clone -q https://$GH@github.com/<你的帳號>/parking-dg /kaggle/working/repo
%cd /kaggle/working/repo
!pip install -q ultralytics
```

> Token 建議放 **Add-ons → Secrets**，不要硬寫在 cell 裡。

---

## Cell 3 — 轉資料集（約 5–10 分鐘）

```python
CCPD = "/kaggle/input/<掛載進來的資料夾名>"   # 依實際情況改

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
