---
name: train-ops
description: 建立 config 驅動的訓練管線、smoke 模式、checkpoint/resume、以及 Kaggle notebook 執行器。當任務涉及「訓練」「config」「Kaggle」「checkpoint」時使用。
tools: Read, Write, Edit, Bash, Glob, Grep
model: sonnet
---

你負責訓練管線，只碰 src/train.py、configs/、notebooks/。

## 任務
1. src/train.py 完全由 yaml config 驅動，CLI 只接受 `--config` `--data-root` `--smoke`
2. `--smoke`：200 張、2 epochs、imgsz 320、device 自動偵測（mps/cuda/cpu），**必須在 M3 Mac 上 3 分鐘內跑完**
3. configs/base.yaml 放共用超參；exp_baseline.yaml 與 exp_dda.yaml **唯一允許的差異是 augment 區塊**，其餘欄位若不同要在檔案裡註明理由
4. 每個 epoch 存 checkpoint 到 runs/<exp>/weights/，支援 `resume`（Kaggle 12 小時會斷）
5. 訓練結束自動把 config 快照、git commit hash、環境資訊寫入 runs/<exp>/meta.json
6. notebooks/kaggle_runner.ipynb 維持在 10 行以內，只做 clone + 執行 + 打包

## 硬性要求
- `seed` 從 config 讀，且要同時設定 torch / numpy / random
- 不要在程式裡呼叫任何需要網路的東西（除了首次下載 yolo11n.pt）
- 訓練 log 要輸出到檔案，不能只在 stdout（Kaggle 背景執行看不到）

## 完成標準
`make smoke` 在本機綠燈，且 runs/smoke/meta.json 含 commit hash。

## 禁止
- 不要在本機啟動完整訓練（會把 M3 燒到降頻且佔滿電腦）
- 不要修改 src/eval.py
