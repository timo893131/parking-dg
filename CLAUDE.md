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

## Kaggle 操作方式
- 主要訓練/評估：`notebooks/KAGGLE_RUNNER.md`，`timchen8931/parking-dg` kernel，git clone + GH_TOKEN secret
- 一次性視覺化小任務：`notebooks/kaggle_viz_kernel/`，`timchen8931/parking-dg-viz` kernel，**可直接從這個 session 用 `kaggle kernels push/status/output` 操作**，不需要你手動貼 cell。不用 git/secret，改掛載 `timchen8931/parking-dg-code` dataset（見該資料夾 README 的同步步驟）

## 目前狀態
（每天更新這一節，2026-12-08 更新）
- [x] D0 環境與 smoke —— conda env `parking-dg`、GitHub private repo（timo893131/parking-dg）、8 個 agent + 3 個 command 就緒，`make smoke` 在 MPS 上 31.3s 綠燈
- [x] D1 baseline 訓練 —— **完成**。Kaggle T4，YOLO11n，30 epochs，CCPD-Base 20000 train / 2000 val，耗時 6377s。`runs/baseline/weights/best.pt`（5.4MB）已 force-add 進 git（例外，見 `.gitignore` 旁的說明 commit），這樣 Kaggle session 重整後不用重訓也能繼續跑後續評估。獨立重新驗證過 `results/ccpd_manifest.json`：train/val 與 8 個 test_* 子集零重複，表①可信
- [x] D2 表① —— `reports/table1_domain_gap.md` 已產出（Base mAP@0.5=0.995，各子集落差 -4.5%~+0.0%），另外做了真實偵測視覺化網格（`results/figs/baseline_detections_grid.png`，含第三方 OCR〔hyperlpr3〕標註車牌文字，非本專案訓練）
- [x] D2 表② —— **完成**。`reports/table2_degradation.md` + `results/figs/baseline_table2_degradation.png`。用第三方 `albumentations` 做測試端擾動（`src/perturb.py` + `src/eval_degradation.py`，**不需要** `src/dda/`，那是選配表③ 用的訓練期 DDA，見 PROJECT_PLAN.md §0.1 v1.2）。val 集固定前 300 張。結果：低光 L3 崩最重（0.995→0.168），雨/感測器雜訊 L3 掉到 ~0.82-0.83，霧最溫和；運動模糊 mAP@0.5 三個強度都持平 0.995 但 mAP@0.5:0.95 有單調下降（0.670/0.661/0.650），是 IoU=0.5 門檻寬鬆的合理現象，不是 bug
- [x] D2 表② 視覺化 —— `results/figs/baseline_perturbation_grid.png`，真實 CCPD 圖在霧/低光/運動模糊 L1-L3 下的偵測結果，跟表②的數字對得上（低光 L3 完全偵測不到、霧 L3 也掉、運動模糊三級都還測得到但框有變模糊）
- [x] exp-auditor 首次審查（`reports/audit_2026-08-25.md`）—— 無 ❌。⚠️ 1：8 個 test_* 子集彼此有重疊（CCPD 官方分類本非互斥，非本專案抽樣問題，train/val↔test 仍零重複），面試需誠實說明。⚠️ 2：表②的無擾動參考值原本借用表①的 test_base 整體數字，已修正——`src/eval_degradation.py` 現在用 `materialize_identity()` 在同一批 val 前 n_images 張上直接實測 L0。順便修掉一個真的 bug：`make smoke` 曾經會把 `reports/table1_domain_gap.md`／`table2_degradation.md` 覆蓋成 smoke 假資料（因為輸出路徑沒有依 exp 名稱區分），現在 smoke 開頭的 exp 一律寫到 `reports/smoke_table*.md`，不動正式報告
- [x] **2026-12 改版（PR timo893131/parking-dg#1–#5，五個疊在一起的分支，尚未合併）**
  - 主要指標改為 **mAP@0.5:0.95**（mAP@0.5 已飽和），表①② 從現有 json 重畫，沒有新數字；表② 的 L0 標「未測」，待 Colab 實測
  - 執行平台改為 **Colab**：`notebooks/colab_runner.ipynb`（由 `tools/build_colab_notebook.py` 產生）。CCPD 從 HF 鏡像下載到本機磁碟，依 `results/ccpd_manifest.json` 逐檔重建同一份切分，checkpoint 存 Drive，可續跑，最後打包 zip。Kaggle 文件保留
  - 表③：`src/augment.py`（物理增強 v1/strong、CLAHE）、`configs/exp_{physaug,physaug_strong,clahe}.yaml`、`src/eval_table3.py`、`src/failure_analysis.py` —— 程式完成，**待 Colab 訓練（每個設定 2–3 小時）**
  - 表④：`src/edge_bench.py` —— 本環境 CPU 延遲已實測（`results/edge/baseline_cpu_local.json`）；TensorRT 與量化後 mAP **待 Colab**
  - 表⑤：`src/risk.py`（新增 feat_fd、24 個驗證條件、bootstrap CI）+ `src/risk_check.py` CLI —— **待 Colab**
  - 包裝：新 README、`app.py`（Gradio）、`.github/workflows/ci.yml`、`docs/interview-notes.md`、`make test`（含 notebook 端到端測試）
- [x] **2026-12-08 表③④⑤ 實測完成**
  - Colab 免費 T4 配額用完（連續約 19 小時 503），改用 Kaggle `tim8989` 帳號：新環境 `parking-dg-kaggle`，`tools/kaggle_run.sh`（程式碼走 private dataset `tim8989/parking-dg-code` 的 git bundle），三個設定在 Kaggle T4 從頭訓練（Colab 上中斷的 physaug 24/30 已捨棄）
  - 表⑤ 在 Colab CPU 跑（commit efc4267）；表③④ 與失敗分析在 Kaggle（commit ae9c57e）。Kaggle 上重跑表① 與原始評估逐位數一致
  - exp-auditor 已審查表⑤ 與表③④（無 ❌ 等級的資料問題；措辭、環境差異、INT8 崩壞等已依審查修正並寫進報告）
- [ ] 待決定：strong 跑 seed=1、新環境重訓 baseline 對照（各約 2.5 小時 Kaggle GPU）；公開前要清理的檔案清單
