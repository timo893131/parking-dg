# parking-dg-viz — 輕量 Kaggle kernel（一次性視覺化任務用）

跟主要的 `parking-dg` kernel（負責 train/eval，見 `notebooks/KAGGLE_RUNNER.md`）分開，
專門用來跑小型、一次性的視覺化任務（例如表② 的擾動偵測對照圖）。

## 跟主 kernel 的差異

**不用 git clone + GH_TOKEN secret**，改成把 repo 的 `src/`、`configs/`、
`runs/baseline/weights/best.pt` 打包成一個私有 Kaggle Dataset
（`timchen8931/parking-dg-code`）掛載進來。原因：純 API push（沒有經過瀏覽器互動過
的全新 kernel）呼叫 `UserSecretsClient` 會穩定失敗（`HTTPError 400`），試過三次都
一樣，懷疑是 Kaggle 平台本身對「從沒被互動執行過的 kernel」的 secrets 存取有限制。
改用 dataset 掛載完全不需要任何 credential，繞開這個問題。

## 本機 src/ 改動之後要同步

```bash
cd notebooks/kaggle_viz_kernel
mkdir -p code_dataset/src code_dataset/configs code_dataset/runs/baseline/weights
rsync -a --exclude '__pycache__' ../../src/ code_dataset/src/
cp -r ../../configs code_dataset/
cp ../../requirements.txt code_dataset/
cp ../../runs/baseline/weights/best.pt code_dataset/runs/baseline/weights/
cat > code_dataset/dataset-metadata.json <<'EOF'
{"title": "parking-dg-code", "id": "timchen8931/parking-dg-code", "licenses": [{"name": "CC0-1.0"}]}
EOF

kaggle datasets version -p code_dataset -m "sync" -r zip
kaggle kernels push -p .
rm -rf code_dataset   # 純暫存，不進 git
```

## 已知限制

- 推上去的每個版本都是**全新 session 從頭跑**，沒有「接續上次執行狀態」這回事
- `src/utils.py` 的 `REPO_ROOT` 依賴 `__file__` 所在位置，如果直接從
  `/kaggle/input/parking-dg-code`（唯讀）import 會導致寫檔失敗——kernel script
  裡先把 `src/`、`configs/` 複製到 `/kaggle/working/repo` 再加進 `sys.path`，
  之後任何用到 `REPO_ROOT` 寫檔的模組（`eval.py`、`eval_degradation.py`、
  `train.py`）才能正常運作
- CCPD dataset 若需要真的解壓（不是只抓幾張圖），還是要抓完整 13GB，沒有辦法只解
  單一子集（試過用 `tar` 抓 member name `ccpd_base`，但封裝內多一層 `CCPD2019/`
  前綴，路徑對不上，會自動 fallback 成整包解壓，要抓緊 5–15 分鐘的等待）
