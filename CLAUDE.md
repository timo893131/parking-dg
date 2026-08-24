# parking-dg — 專案憲章

## 這是什麼
華碩智慧停車柱情境的跨域強健性驗證。四天期限，目的是面試論證，不是研究。

## 硬約束
- 開發在 MacBook Air M3，**正式訓練一律在 Kaggle（T4）**，不在本機跑
- 所有邏輯在 repo 裡，Kaggle notebook 只做 clone + 執行
- seed 一律 0，所有實驗必須可重現
- results/ 是唯一產出目錄，reports/ 裡的每個數字都要能追溯到 results/*.json
- 本機虛擬環境固定用 conda env `parking-dg`（python 3.11, arm64）。啟動：`conda activate parking-dg`

## 工作流程
1. 改程式 → `make smoke`（本機，必須 3 分鐘內綠燈）→ git push
2. Kaggle 執行 → 下載 results.zip → 解壓到 results/ → git commit
3. 表格定稿前必須先跑 exp-auditor

## Agent 編制
`data-eng` → `dda-lab` → `train-ops` → `eval-analyst` → `edge-bench` → `site-risk` → `exp-auditor`（唯讀，表格定稿前必跑）→ `pitch-writer`（僅 D4）。
你自己是 orchestrator，每天用 plan mode 決定當天要派誰。各 agent 的可寫入範圍與硬性要求見 `.claude/agents/*.md`，不要越界修改別人負責的檔案。

## 絕對禁止
- 手動填寫、估算、或美化任何實驗數字
- 在本機啟動完整訓練
- 週四 18:00 之後修改 src/ 下的任何檔案

## 目前狀態
（每天更新這一節，2026-08-24 更新）
- [x] D0 環境與 smoke —— conda env `parking-dg`、GitHub private repo（timo893131/parking-dg）、8 個 agent + 3 個 command 就緒，`make smoke` 在 MPS 上 31.3s 綠燈
- [x] D1 baseline 訓練 —— **完成**。Kaggle T4，YOLO11n，30 epochs，CCPD-Base 20000 train / 2000 val，耗時 6377s。`runs/baseline/weights/best.pt` 已下載回本機（未進 git，依 `.gitignore`）。獨立重新驗證過 `results/ccpd_manifest.json`：train/val 與 8 個 test_* 子集零重複，表①可信
- [x] D2 表① —— `reports/table1_domain_gap.md` 已產出（Base mAP@0.5=0.995，各子集落差 -4.5%~+0.0%），另外做了真實偵測視覺化網格（`results/figs/baseline_detections_grid.png`，含第三方 OCR〔hyperlpr3〕標註車牌文字，非本專案訓練）
- [ ] D2 表② —— **程式已完成，還沒在 Kaggle 上跑**。修正了先前的錯誤認知：表② 用第三方 `albumentations` 做測試端擾動（`src/perturb.py` + `src/eval_degradation.py`），**不需要** `src/dda/` 模組（那是選配的表③ 訓練期 DDA，跟表② 無關，見 PROJECT_PLAN.md §0.1 v1.2）。本機結構測試已通過，並修掉一個真實效能問題（`RandomFog` 在原始解析度下每張圖約 8 秒，2000×3 會跑 13+ 小時，已用降/升取樣修到可接受速度）。下一步：在 Kaggle notebook 跑 `notebooks/KAGGLE_RUNNER.md` 的 **Cell 5b**
- [ ] D3 表③④⑤ —— 未開始
- [ ] D4 包裝 —— 未開始
