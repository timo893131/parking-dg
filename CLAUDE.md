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
（每天更新這一節）
- [ ] D0 環境與 smoke
- [ ] D1 baseline 訓練
- [ ] D2 表①②
- [ ] D3 表③④⑤
- [ ] D4 包裝
