---
description: 檢查 repo 是否已準備好推上 Kaggle 執行（依 notebooks/KAGGLE_RUNNER.md 的 6 個 cell）
---

在把訓練丟去 Kaggle 之前，逐項確認：

1. `git status` 乾淨、且已 push 到 GitHub（Kaggle notebook 只 clone，不會看到本機未 commit 的變更）
2. `configs/exp_baseline.yaml`（以及若存在的 `exp_dda.yaml`）與 `configs/base.yaml` 的差異僅限 `augment` 區塊 —— 用 `git diff` 或直接讀檔確認
3. `src/train.py` 沒有任何硬編路徑（`/kaggle/input/...`），資料根目錄一律透過 `--data-root` / config 的 `ds_root` 傳入
4. `notebooks/KAGGLE_RUNNER.md` 的 6 個 cell 內容與目前的 CLI 介面（`src/train.py` / `src/eval.py` 的參數）一致，若 CLI 改過但文件沒改，更新它
5. 確認 requirements 沒有本機專屬套件（如 coremltools）誤植進 Kaggle 安裝步驟

全部通過才回報「可以上 Kaggle」；任何一項不通過就列出具體要改的檔案與行號。
