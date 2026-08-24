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
- [ ] D1 baseline 訓練 —— **進行中**：Kaggle T4 kernel `timchen8931/parking-dg` 正在跑 Cell 4（訓練），CCPD 資料已用 `binh234/ccpd2019` 正確轉換（train 20000 / val 2000 / 8 個 test 子集各 2000），sanity 健檢發現 7 個測試子集彼此有少量重疊（1–4%），判定為 CCPD 官方子集本身非互斥的已知特性、非訓練污染（train/val 跟所有 test 子集零重複），不影響訓練有效性，已決定不中斷。尚未拿到 `best.pt`
- [ ] D2 表①② —— 待 D1 的 `results.zip` 下載回本機後，跑 `eval-analyst`
- [ ] D3 表③④⑤ —— 未開始
- [ ] D4 包裝 —— 未開始
