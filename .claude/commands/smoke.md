---
description: 本機煙霧測試 — 產生合成資料並跑 2-epoch 訓練，驗證整條管線可執行
---

依序執行，任何一步失敗就停下來回報，不要自行「修過去」：

1. `conda activate parking-dg`（若尚未啟用）
2. `make synth` — 產生合成資料並轉成 YOLO 格式
3. `make smoke` — 2 epochs 煙霧測試，**必須在 3 分鐘內完成**
4. 確認 `runs/smoke/weights/best.pt` 與 `runs/smoke/meta.json` 存在，且 meta.json 的 `env.git_hash` 不是 `unknown`
5. 回報耗時、device（應為 `mps`）、以及 meta.json 內容摘要

若任何一步的錯誤看起來像環境問題（缺套件、路徑錯誤），直接修；若像是資料或模型設計問題，停下來回報。
