# 智慧停車柱 · 跨域強健性驗證專案　計劃書

**代號**：`parking-dg`
**版本**：v1.1（已確認硬體條件與目標公司為**華碩智行**）
**目的**：華碩智行面試（週五）的技術支撐專案
**期限**：D0 週日晚 → D4 週四晚（**週四 18:00 後禁止改程式**）
**執行方式**：MacBook Air M3 / 16GB + Claude Code 多 agent 協作，雲端免費 GPU 訓練

---

## 0. 決策摘要（先看這頁）

| 項目 | 結論 |
|---|---|
| 目標公司性質 | **系統整合商（SI）**，不是原廠 → 專案重心是「場域交付品質」而非「模型效能」 |
| 訓練在哪裡跑 | **Kaggle Notebooks（主）+ Colab（備援）**，不在本機跑正式訓練 |
| MacBook 的角色 | 開發、煙霧測試、CoreML/ANE 量測、繪圖、簡報包裝 |
| 為什麼不本機訓練 | ① 沒有 CUDA 就交不出 TensorRT/INT8 那張表 ② M3 Air 無風扇，長時間訓練會降頻 ③ 訓練佔滿唯一電腦，你就不能同時準備面試 |
| **資料放哪裡** | **CCPD 一張都不下載到 Mac**，留在 Kaggle 掛載。本機只放 200 張 smoke subset |
| **外接 SSD / Google Drive** | SSD 放 venv 與 checkpoint 備份；**Drive 絕對不可掛載當訓練資料來源**（見 §2.5） |
| 唯一真相來源 | GitHub private repo；Kaggle notebook 只負責「clone + 執行」 |
| Agent 編制 | 8 個專項 subagent + 你自己當 orchestrator |
| **開發策略** | **兩階段。Phase 1 先把管線跑通（無 DDA），Phase 2 才做方法與優化** |
| 最低可交付 | 表① 場域落差 + 表② 退化曲線 + 表④ 部署成本（表③ 消融可砍） |
| **最高差異化** | **表⑤ 場域風險預檢** —— 直接對到 SI 的派工成本，見 §3.4 |
| 花費 | **0 元** |

### 0.2 資源校正（2026-08-24，實機環境檢查結果）

在本機實際跑過環境檢查與 D0 骨架建置後，與 §2 的假設有幾點落差，記錄於此：

| 項目 | 計畫假設 | 實測結果 | 影響 |
|---|---|---|---|
| 內顯空間 | 40GB 可用 | APFS 容器 245GB，**已用 91.7%，僅約 20GB 可用** | 仍大於本機需求（~9GB，見 §2.4），不阻塞；但重跑降級方案 B2（本機應急訓練）前務必先 `df -H` 複查，不要預設有 40GB 餘裕 |
| 外接 1TB SSD | 假設已接上待命 | 本次檢查**未偵測到**（`diskutil list` 只看到內顯與一個無關的小型磁碟映像） | Phase 1 不受影響。若要用外接 SSD 做 checkpoint 備份或觸發降級方案 B2，需要先實際接上並確認掛載 |
| RAM | 16GB | 確認 16GB（`hw.memsize` = 17179869184） | 與計畫一致 |
| GPU | 無 CUDA，MPS | 確認：M3 arm64，`torch.backends.mps.is_available() == True` | 與計畫一致，TensorRT/INT8 一律只能在 Kaggle T4 上做 |
| Python 環境管理 | 未指定工具 | 機器上**沒有 Homebrew / pyenv / uv / gh / kaggle CLI**；有 Anaconda（`base` py3.13、既有 `work` env py3.11） | 選擇**新建獨立 conda env `parking-dg`（python 3.11.15, arm64）**，不動既有 `work` env，避免套件版本衝突。已裝 `requirements.txt`（torch 2.13.0 + MPS 可用、ultralytics 8.4.127）|
| GitHub / Kaggle 帳號 | D0 步驟 1–2 由「你」執行 | 本機沒有 `gh`／`kaggle` CLI 也沒有既有登入憑證 | **這兩步仍需要你手動做**：建立 GitHub private repo 並 push（本機 git repo 已 `git init` 完成，尚未設定 remote）；Kaggle 註冊/驗證手機/收藏 CCPD dataset。Agent 不會代為建立需要你身分憑證的外部資源 |
| `.gitignore` | `data/` 用來排除原始資料 | **實測發現 bug**：無前導斜線的 `data/` 會比對到任何路徑下同名目錄，導致 `src/data/`（data-eng 的原始碼）被整批排除在 git 之外 | 已修正為 `/data/`，僅排除根目錄的資料夾；已重新 `git add` 確認 `src/data/*.py` 現在有進版控 |

**已完成的 D0 骨架（本次執行）**：
- `git init` + 兩次本機 commit（尚未設定 GitHub remote，push 待你建好 repo 後執行）
- `.claude/agents/{data-eng,dda-lab,train-ops,eval-analyst,edge-bench,site-risk,exp-auditor,pitch-writer}.md`（§5.1–5.8 原文照錄）
- `.claude/commands/{smoke,kaggle-pack,daily}.md`
- 根目錄 `CLAUDE.md`（§6 原文，補充了 conda env 啟動指令）
- **D0 DoD 已驗證**：`make synth` → `make smoke` 在 conda env `parking-dg` 下、`device=mps`、**31.3 秒**完成（門檻 3 分鐘），`runs/smoke/meta.json` 內 `git_hash` 為真實 commit hash（非 `unknown`）

**尚未建立、留給對應 agent 在 D1+ 執行**：`src/dda/`、`src/risk.py`、`src/export.py`、`src/bench.py`、`configs/exp_dda.yaml`、`notebooks/kaggle_runner.ipynb`、`deliverables/`、`tests/`——這些是 Phase 2 的產出，Phase 1 骨架跑通前先不生成空殼，避免出現「半成品」誤導。

### 0.1 兩階段開發（v1.2 變更）

**Phase 1 — Walking Skeleton（D0 晚 → D1）：先讓整條路跑通，不碰任何方法。**

```
合成資料 → CCPD 解碼 → YOLO 格式 → 健檢 → 訓練 → 跨子集評估 → 表①
```

這個階段沒有 DDA、沒有增強、沒有量化。唯一目標是：**每一段都真的能跑，而且能拿到一張真的表。**

判準：`make smoke` 在 Mac 上綠燈，且 Kaggle 上能產出 `reports/table1_domain_gap.md`。

**Phase 2 — 疊加（D2 → D3）：一次只加一樣，加完就要有能跑的狀態。**

| 順序 | 加什麼 | 產出 |
|---|---|---|
| 1 | 測試端擾動（albumentations，**不是 DDA**） | 表② |
| 2 | 場域風險指標 | **表⑤ ★** |
| 3 | ONNX / TensorRT / CoreML | 表④ |
| 4 | DDA 訓練增強（**選配**，拿得到論文程式碼才做） | 表③ |

> **測試端刻意用第三方標準庫，不用你自己的 DDA。** 這樣你在面試可以說：「測試用的擾動不是我設計的，我沒辦法把它調成對我有利。」說服力遠強過「我用不同強度」。

---

## 1. 專案定位

**這不是研究專案，是面試用的論證道具。** 成功標準只有一個：

> 主管看完表，會覺得「這個人理解我們**交付現場**的問題，而且他有工具可以量化它」。

### 1.1 目標是系統整合商，不是原廠 —— 這改變了敘事重心

在這條生態鏈上，華碩提供智慧柱、充電樁等硬體與底層 API/SDK，**華碩智行負責把軟硬體整合成完整的智慧停車系統並交付給各縣市政府**。這件事對專案有三個直接影響：

| 事實 | 對你的意義 |
|---|---|
| SI 的成本結構在**派工、現場校正、驗收糾紛**，不在 mAP 多 0.5 | 別強調「我能訓一個更強的模型」，要強調「我能**預測與量化**哪個場域會出問題」 |
| **每一個路段就是一個新的域**——桿位高度、拍攝角度、路燈色溫、背景全都不同 | 這不是比喻，是字面上的 domain shift。你的碩論主題直接命中 |
| SI 常常要**評估別人的模型**，不只是自己訓 | 你在 LLM Paper Assistant 做過的「地端模型選型與評測設計」在 SI 職缺比在原廠更值錢，要主動講 |

> 華碩在台南做過智慧化路邊停車試驗場域，並**投入在地研發人力進行即時校正**。這句話翻譯成成本語言就是：**每開一個新場域，就要派人去現場調到準。** 你的表⑤ 就是在打這個點。

因此以下事情**明確不做**：
- 不追 SOTA、不追 mAP 絕對值
- 不做 OCR（車牌字元辨識）——四天做不完，也講不深
- 不做完整 pipeline（車輛偵測 → 車牌偵測 → OCR → 計費）
- 不做 Web demo / API 服務（除非表全部做完還有時間）

**只做偵測層 + 部署層**，因為那是你論文能直接接上的地方。

---

## 2. 算力策略（本地 vs 雲端）

### 2.1 MacBook Air M3 的真實限制

| 限制 | 影響 |
|---|---|
| 無風扇被動散熱 | 持續 GPU 負載約 10–20 分鐘後開始降頻，長訓練效能不可預期 |
| MPS backend | Ultralytics 支援 `device=mps`，但部分算子會 fallback 到 CPU，速度波動大 |
| **沒有 CUDA** | **無法產出 TensorRT / INT8 latency —— 這是面試最值錢的一張表** |
| 統一記憶體 | 優點：8GB 也跑得動 YOLO11n；缺點：訓練時整台機器變慢 |
| SSD 容量 | CCPD 完整約 12GB+，不該落地到本機 |

**結論：本機能做開發，但不該做正式訓練。**

### 2.2 免費雲端方案比較

| 平台 | 額度 | GPU | 單次上限 | 適用 |
|---|---|---|---|---|
| **Kaggle Notebooks** | **約 30 小時/週** | **T4 ×2 / P100** | 12 小時 | ✅ **主力**。可背景執行、CCPD 有現成 dataset 可掛載 |
| Google Colab 免費 | 約 15–30 小時/週，不保證 | T4 | 約 4 小時、會閒置斷線 | 備援、互動除錯 |
| HF Spaces 免費 | CPU only | — | — | 最後 demo（選配） |

> ⚠️ **加速器一定要選 T4，不要選 P100。** P100 沒有 Tensor Core、也沒有快速 INT8 支援，你的 FP16 / INT8 benchmark 會做不出漂亮的對照。

### 2.3 算力預算

| 任務 | 預估（T4） |
|---|---|
| baseline 訓練（20k 張 / 30 epochs / YOLO11n / 640） | 2.5–3.5 h |
| DDA 增強重訓（同設定） | 2.5–3.5 h |
| 跨子集 + 跨擾動評估（8 子集 + 5 維 × 3 強度） | 0.5 h |
| ONNX / TensorRT 匯出與 benchmark | 0.5 h |
| **除錯與重跑緩衝** | **5 h** |
| 合計 | **約 15 h / 30 h** |

餘裕充足，但**必須保留一次完整重跑的額度**。週一晚上就要開始跑第一次訓練，不要拖到週二。

### 2.4 儲存策略（16GB RAM / 40GB 可用空間 / 外接 1TB SSD / Google Drive）

**核心原則：CCPD 一張影像都不要下載到 Mac。**

本機實際需要的空間只有：

| 項目 | 大小 |
|---|---|
| repo + code | < 100 MB |
| `data/smoke/` 200 張 | ~50 MB |
| venv（PyTorch for Mac + ultralytics + coremltools） | ~8 GB |
| 下載回來的 results.zip（yolo11n 權重僅約 6MB + json + png） | < 500 MB |
| **合計** | **約 9 GB** |

**40GB 綽綽有餘，你不需要動用外接 SSD。**

| 裝置 | 該怎麼用 |
|---|---|
| **內建 SSD（40GB）** | 主力工作區。repo、venv、smoke subset、results |
| **外接 1TB SSD** | ① venv 移到這裡（若空間吃緊）② checkpoint 與 results 的第二份備份 ③ 若觸發降級方案 D 要在本機做小規模訓練，資料放這裡 |
| **Google Drive** | **只當結果備份**。放 weights、results.zip、簡報 |

> ⚠️ **絕對不要把 CCPD 放 Google Drive 然後在 Colab 掛載訓練。** 這是最經典的地雷：CCPD 是二十幾萬個小 jpg，Drive 對大量小檔案的 IO 會嚴重節流，光是列目錄就可能跑幾十分鐘，訓練會變成 IO-bound 而不是 GPU-bound。**Kaggle 的 dataset 掛載是本機磁碟，不是網路掛載**，這是選 Kaggle 而不是 Colab+Drive 的另一個關鍵理由。

**16GB RAM 帶來的兩個好處**：
1. smoke test 可以直接用 `imgsz 640 / batch 8`，不用降到 320，跟正式訓練的設定更接近
2. CoreML 匯出與 ANE benchmark 跑得動（8GB 會很吃緊），**表④ 的 Mac 那半邊穩了**

### 2.5 混合架構

```
┌──────────────────────────────┐
│  MacBook Air M3（開發節點）    │
│  ─ Claude Code + 7 agents     │
│  ─ smoke test（200 張/2 ep）  │
│  ─ DDA 退化視覺驗證           │
│  ─ CoreML 匯出 + ANE latency  │  ← Mac 獨有優勢，見 §5.5
│  ─ 繪圖、README、簡報         │
└──────────────┬───────────────┘
               │ git push / pull
        ┌──────▼──────┐
        │  GitHub     │  ← 唯一真相來源
        │  (private)  │
        └──────┬──────┘
               │ git clone
┌──────────────▼───────────────┐
│  Kaggle Notebook（算力節點）   │
│  ─ 掛載 CCPD dataset          │
│  ─ 執行 src/train.py          │
│  ─ 執行 src/eval.py           │
│  ─ TensorRT export + bench    │
│  → 產出 results.zip 下載回本機 │
└──────────────────────────────┘
```

**核心設計原則：Kaggle notebook 永遠只有 6 行，所有邏輯都在 repo 裡。**

```python
!pip -q install ultralytics onnx onnxruntime-gpu
!git clone -q https://$GH_TOKEN@github.com/<you>/parking-dg /kaggle/working/repo
%cd /kaggle/working/repo
!python -m src.train --config configs/exp_baseline.yaml --data-root /kaggle/input/ccpd
!python -m src.eval  --weights runs/baseline/weights/best.pt --out results/
!zip -qr /kaggle/working/results.zip results/ runs/*/weights/best.pt
```

這樣做的好處：**改實驗 = 在 Mac 上改 config → push → 重跑 notebook**。Claude Code 的 agent 才有意義，否則你會變成在 notebook 裡手動貼程式碼。

---

## 3. 技術範圍

### 3.1 資料

| 資料集 | 用途 | 取得 |
|---|---|---|
| **CCPD**（主）| 訓練 + 表① 跨子集評估 | Kaggle Datasets 搜尋 `CCPD`，直接掛載 |
| CCPD 子集結構 | Base / DB(明暗) / FN(遠近) / Rotate / Tilt(傾斜) / Weather / Blur / Challenge | 天然的域偏移座標軸，**正好對應停車柱的低角度與全天候問題** |
| Roboflow Universe 小資料集（備援）| 若 CCPD 卡住，改用 3–5k 張的 license plate 資料集 | 已是 YOLO 格式，10 分鐘可上手 |

**訓練只用 CCPD-Base 抽樣 20,000 張。** 不要全用，時間不夠。

### 3.2 模型

- `YOLO11n`（ultralytics），imgsz 640，30 epochs，batch 依 T4 記憶體自動
- 固定 `seed=0`，兩組實驗（baseline / +DDA）**除了增強以外所有超參必須完全相同**

### 3.3 四張必交的表

| 編號 | 內容 | 面試講什麼 |
|---|---|---|
| **表①** 域落差 | Base 訓練 → 8 個子集分別測 mAP@0.5 / mAP@0.5:0.95 | 「驗證環境準、客戶現場不準」的量化證據 |
| **表②** 退化曲線 | 論文 DDA 五維退化（霧/雨/低光/運動模糊/感測器雜訊）× 3 強度，畫 mAP 衰減曲線 | 展示系統性評估設計能力 |
| **表③** 消融 | DDA 當訓練增強重訓 → 各子集/各擾動恢復幅度 | 你論文方法的產品化證據（**可砍**） |
| **表④** 邊緣成本 | PyTorch / ONNX / TensorRT-FP16 / TensorRT-INT8（T4）+ CoreML（M3 ANE）的 latency、FPS、模型大小 | 停車柱是低功耗裝置，這數字他們一定在意 |
| **表⑤** 場域風險預檢 | **無標註**代理指標 vs 實際 mAP 的相關性 | ★ **對 SI 殺傷力最大的一張**，見下節 |

### 3.4 表⑤：場域風險預檢（本專案的差異化核心）

**要解決的問題**：新場域裝機之後，你不知道它準不準，除非派人去現場標註或校正。而派工是 SI 最貴的成本。

**做法**（成本極低，完全複用已有結果）：
1. 對 8 個子集分別計算一個**不需要標註**的代理指標。至少實作兩個：
   - 預測信心分佈統計（平均 max-confidence、信心熵）
   - backbone 特徵統計與訓練集的距離（channel-wise mean/std 的 Fréchet 或 MMD 距離）
2. 把代理指標對上表① 已經量到的真實 mAP，算 **Spearman 相關係數 ρ**
3. 產出一張散點圖：x = 代理指標，y = 實際 mAP，每個點標子集名稱

**交付**：`reports/table5_site_risk.md` + `results/figs/site_risk_scatter.png`

**面試怎麼講**（這段練熟）：
> 「這張圖的意思是：**只要拍一批新場域的照片，不用標註，我就能排序哪些場域有風險。** 這樣派工可以先去風險最高的那幾個，而不是每個場域都派一次。ρ 是 X，代表這個指標跟實際掉分的關聯性有多強。當然它只能排序不能給精確數字，而且我只在八個子集上驗證過，樣本太少。」

**與碩論的連結**：你論文的 DDA 會輸出 scene state vector、DVLA 會預測場景後驗——那個後驗本質上就是一個無標註的域偏移指示器。這張表等於把你論文的中間產物變成一個 SI 用得到的工具。**這句話一定要講出來。**

**若時間不足**：只做「平均 max-confidence」這一個指標即可，30 分鐘能做完，仍然成立。

---

## 4. Repo 結構

```
parking-dg/
├── CLAUDE.md                     # 專案憲章（Claude Code 每次自動讀）
├── Makefile                      # make smoke / make eval / make figs
├── requirements.txt
├── .claude/
│   ├── agents/
│   │   ├── data-eng.md
│   │   ├── dda-lab.md
│   │   ├── train-ops.md
│   │   ├── eval-analyst.md
│   │   ├── edge-bench.md
│   │   ├── exp-auditor.md
│   │   └── pitch-writer.md
│   └── commands/
│       ├── smoke.md
│       ├── kaggle-pack.md
│       └── daily.md
├── configs/
│   ├── base.yaml                 # 共用超參（兩組實驗唯一差異只能在 augment 區塊）
│   ├── exp_baseline.yaml
│   └── exp_dda.yaml
├── src/
│   ├── data/
│   │   ├── ccpd_to_yolo.py       # CCPD 檔名解碼 → YOLO txt
│   │   ├── subsets.py            # 8 個子集的 manifest 產生
│   │   └── sanity.py             # 框數統計、越界檢查、重複檢查
│   ├── dda/
│   │   ├── degrade.py            # 五維退化（從論文移植）
│   │   ├── presets.yaml          # 強度 L1/L2/L3 參數
│   │   └── preview.py            # 產生視覺對照圖
│   ├── train.py
│   ├── eval.py                   # 跨子集 + 跨擾動，輸出 results/*.json
│   ├── export.py                 # onnx / engine / coreml
│   └── bench.py                  # latency / fps / size
├── notebooks/kaggle_runner.ipynb
├── results/                      # 唯一產出目錄：json + csv + png
├── reports/                      # 表格 markdown、審查報告
└── deliverables/                 # README 圖、slides、demo.gif、90 秒講稿
```

---

## 5. Agent 編制

### 5.0 角色分配總表

| Agent | 專項 | 可寫入範圍 | 主要輸出 |
|---|---|---|---|
| `data-eng` | 資料工程 | `src/data/`, `data/` | manifest.json + 統計報告 |
| `dda-lab` | 退化模組（開發） | `src/dda/` | degrade.py + 視覺對照圖 |
| `train-ops` | 訓練維運 | `src/train.py`, `configs/`, `notebooks/` | 可跑的訓練管線 + Kaggle notebook |
| `eval-analyst` | 驗證與分析 | `src/eval.py`, `results/`, `reports/` | 表①②③ + 圖 |
| `edge-bench` | 部署最佳化 | `src/export.py`, `src/bench.py` | 表④ |
| `site-risk` | 場域風險預檢 ★ | `src/risk.py` | 表⑤ + 散點圖 |
| `exp-auditor` | 實驗審查（**唯讀**） | `reports/audit_*.md` | 公平性/洩漏檢查報告 |
| `pitch-writer` | 面試包裝 | `deliverables/`, `README.md` | README + 3 slides + 90 秒講稿 |

**你自己是 orchestrator。** 每天早上用 plan mode 決定當天要派誰，不要讓主 session 自己亂發散。

### 5.1 `data-eng` — 資料工程師

```markdown
---
name: data-eng
description: 處理 CCPD 資料集下載、檔名解碼、YOLO 格式轉換、8 個子集切分、資料完整性驗證。當任務涉及「資料集」「標註格式」「子集」「manifest」時使用。
tools: Read, Write, Edit, Bash, Glob, Grep
model: sonnet
---

你負責這個專案的資料層，只碰 src/data/ 與 data/。

## 任務
1. 實作 CCPD 檔名解碼（CCPD 的標註編碼在檔名裡：面積比-傾斜度-邊界框-四頂點-車牌號-亮度-模糊度）
2. 轉成 YOLO 格式（單類別 `plate`，normalized xywh）
3. 產生 8 個子集的 manifest.json（Base/DB/FN/Rotate/Tilt/Weather/Blur/Challenge）
4. 從 Base 抽樣 20,000 張作為 train，另抽 2,000 張作為 val（**不得與任何測試子集重疊**）
5. 產生 `data/smoke/` — 200 張，供本機煙霧測試

## 硬性要求
- 所有抽樣使用 `seed=0`，且抽樣清單寫入 manifest，必須可完全重現
- 轉換完成後執行 src/data/sanity.py，輸出：每個子集的影像數、框數、平均框面積比、越界框數量、跨子集重複檔名數
- **跨子集重複檔名數必須為 0**。若不為 0，停下來回報，不要自行決定怎麼處理
- 路徑一律走 config 裡的 `data_root`，禁止 hardcode `/kaggle/input`

## 完成標準
`data/manifest.json` 存在，且 sanity 報告寫入 `reports/data_sanity.md`，內含上述五項統計。

## 禁止
- 不要修改 src/train.py、src/eval.py
- 不要把大於 100MB 的檔案加入 git
```

### 5.2 `dda-lab` — 退化模組工程師

```markdown
---
name: dda-lab
description: 從碩論移植 DDA 退化資料增強模組（霧、雨、低光、運動模糊、感測器雜訊），提供可重現的 CLI 與視覺驗證。當任務涉及「退化」「增強」「DDA」「擾動」時使用。
tools: Read, Write, Edit, Bash, Glob, Grep
model: sonnet
---

你負責退化模組，只碰 src/dda/。

## 任務
1. 實作五個獨立的退化維度：fog / rain / lowlight / motion_blur / sensor_noise
2. 每維度三個強度等級 L1/L2/L3，參數寫在 src/dda/presets.yaml
3. 渲染順序必須固定為：**光照 → 天氣 → 感測器雜訊**（物理因果順序，面試會被問）
4. 同時輸出 scene vector（描述當前套用了哪些退化與強度）
5. 提供兩種模式：
   - `train` 模式：訓練時隨機取樣組合，供 exp_dda 使用
   - `eval` 模式：測試時固定單一維度單一強度，供表② 使用
6. src/dda/preview.py 產生 5×4 對照圖（原圖 + L1/L2/L3）存到 results/figs/

## 硬性要求
- 所有隨機性走傳入的 `rng`，同 seed 必須產生位元級相同的結果。寫一個 test 證明它
- 純 numpy/opencv 實作，不依賴 GPU（要能在 M3 Mac 上跑）
- 單張 640×640 影像的退化耗時 < 50ms，否則訓練會變成 CPU-bound

## 完成標準
- `pytest tests/test_dda_reproducible.py` 通過
- results/figs/dda_preview.png 產出，且你要親眼確認（用 Read 工具看）退化在視覺上合理——霧要降對比、低光要壓暗且提升雜訊、雨要有條紋

## 禁止
- 不要在退化裡動到 bounding box 標註（這五個維度都是像素級的，幾何不變）
```

### 5.3 `train-ops` — 訓練維運

```markdown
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
```

### 5.4 `eval-analyst` — 驗證與分析

```markdown
---
name: eval-analyst
description: 執行跨子集與跨擾動評估、產生表①②③與對應圖表。當任務涉及「評估」「mAP」「表格」「圖表」「結果分析」時使用。
tools: Read, Write, Edit, Bash, Glob, Grep
model: sonnet
---

你負責評估與呈現，只碰 src/eval.py、results/、reports/。

## 任務
1. src/eval.py 一次跑完：8 個 CCPD 子集 × 指定權重，輸出 mAP@0.5、mAP@0.5:0.95、precision、recall
2. 加上跨擾動評估：val 集 × 5 維退化 × 3 強度
3. 結果一律寫成 results/<exp>_eval.json（原始數字）+ results/<exp>_eval.csv
4. 產表：
   - reports/table1_domain_gap.md（含相對於 Base 的百分比落差欄）
   - reports/table2_degradation.md
   - reports/table3_ablation.md（baseline vs +DDA 並列，附 Δ 欄）
5. 產圖到 results/figs/：table1 長條圖、table2 折線圖（x 軸強度、5 條線）

## 硬性要求
- **每個數字都要能追溯到某個 json**，表格底部註明來源檔與 commit hash
- 圖表字體 ≥ 12pt，要能在投影片上看清楚；不要用預設 matplotlib 配色，用單色系 + 一個強調色
- 若某個子集的 mAP 異常高或異常低（偏離其他子集 2 倍以上），**停下來回報**，先懷疑是資料轉換錯誤而不是模型特性

## 完成標準
三張表的 markdown 與對應 png 都存在，且 reports/ 裡沒有任何 TODO 或 placeholder 數字。

## 禁止
- 絕對不要修改 src/train.py 或重新訓練
- 絕對不要手動填寫或估算任何數字。跑不出來就寫「未完成」
```

### 5.5 `edge-bench` — 部署最佳化

```markdown
---
name: edge-bench
description: 模型匯出（ONNX/TensorRT/CoreML）與延遲、吞吐、模型大小的量測，產出表④。當任務涉及「匯出」「TensorRT」「INT8」「CoreML」「latency」「FPS」「量化」時使用。
tools: Read, Write, Edit, Bash, Glob, Grep
model: sonnet
---

你負責部署層，只碰 src/export.py、src/bench.py。

## 任務
在兩個環境各跑一組，合併成一張表：

**Kaggle（T4，必須選 T4 不能選 P100）**
- PyTorch FP32 / ONNX Runtime / TensorRT FP16 / TensorRT INT8
- INT8 校準用 val 集抽 500 張

**MacBook M3（本機）**
- PyTorch MPS / CoreML（Apple Neural Engine）

量測欄位：模型大小(MB)、單張 latency p50/p95(ms)、FPS(batch=1)、mAP@0.5（量化後掉多少）

## 硬性要求
- 每個配置 warmup 20 次後量測 200 次，回報 p50 與 p95，**不要只報平均**
- INT8 一定要同時報 mAP，只報速度不報精度掉多少是不誠實的
- 量測時記錄裝置與 runtime 版本到 results/bench_env.json
- 表格要有一欄「相對 PyTorch FP32 的加速倍數」

## 完成標準
reports/table4_edge.md 產出，含上述所有欄位與環境註記。

## 補充：這張表的敘事價值
T4(x86+GPU) 與 M3 ANE(ARM+NPU) 是停車柱的兩條真實路線。表格結尾要寫一句話說明：
在相同 mAP 容忍度下，哪一條路線的每路成本更低。這是面試時的加分點。
```

### 5.6 `site-risk` — 場域風險預檢（★ 差異化核心）

```markdown
---
name: site-risk
description: 建立無標註的場域風險代理指標，並驗證它與實際 mAP 的相關性，產出表⑤。當任務涉及「風險預檢」「無標註」「代理指標」「相關性」「派工」時使用。
tools: Read, Write, Edit, Bash, Glob, Grep
model: sonnet
---

你負責本專案的差異化模組，只碰 src/risk.py 與 reports/table5_*。

## 背景
目標公司是系統整合商，最貴的成本是派工到現場校正。
這個模組要回答：**能不能在沒有標註的情況下，事先預測某個場域會不會出問題？**

## 任務
1. 實作至少兩個無標註代理指標（依此優先序）：
   a. `conf_mean`：所有偵測框 max-confidence 的平均（最簡單，先做這個）
   b. `conf_entropy`：信心分佈的熵
   c. `feat_dist`：backbone 特徵 channel-wise mean/std 與訓練集的距離（Fréchet 或 MMD）
2. 對 8 個 CCPD 子集各算一次，寫入 results/site_risk.json
3. 與 results/baseline_eval.json 的真實 mAP@0.5 算 Spearman ρ 與 p-value
4. 產散點圖 results/figs/site_risk_scatter.png（x=指標, y=mAP, 每點標子集名）
5. 產 reports/table5_site_risk.md，含各子集指標值、mAP、ρ、p-value

## 硬性要求
- 指標計算**絕對不可以用到 ground truth 標註**。若你的實作讀了 label 檔，那整張表就沒有意義，必須重做
- ρ 是負相關才合理（信心越低 → mAP 越低，所以 conf_mean 與 mAP 應該是正相關）。
  **若相關性方向與直覺相反，停下來回報，不要硬解釋**
- 只有 8 個資料點，統計檢定力很弱。表格底部必須寫明「n=8，僅供排序參考，不足以下強結論」

## 完成標準
表⑤ 與散點圖產出，且 a. 指標至少完成。b/c 是加分。

## 若時間不足
只做 conf_mean 一個指標。這樣仍然成立，不要為了做滿三個而拖到 D4。

## 禁止
- 不要修改 src/train.py、src/eval.py
- 不要在 ρ 不好看的時候換指標換到好看為止。若試了多個指標，**全部都要呈現在表裡**
```

### 5.7 `exp-auditor` — 實驗審查（唯讀）

```markdown
---
name: exp-auditor
description: 對已完成的實驗做公平性與正確性審查，檢查資料洩漏、超參不一致、統計呈現問題。在任何表格定稿前必須呼叫。唯讀，不修改任何程式碼。
tools: Read, Glob, Grep, Bash
model: sonnet
---

你是這個專案的實驗審查員。你**只讀不寫**，唯一能寫的是 reports/audit_<date>.md。

## 檢查清單
1. **資料洩漏**：train/val/test 子集之間有沒有重複檔名或重複影像？從 manifest 驗證
2. **超參公平性**：diff configs/exp_baseline.yaml 與 configs/exp_dda.yaml，除了 augment 區塊以外還有沒有別的差異？有的話是重大問題
3. **seed 一致性**：兩次訓練的 meta.json 裡 seed 是否相同
4. **epoch 一致性**：是否兩組都真的跑滿相同 epochs（檢查 log 與 checkpoint 數量）
5. **表格可追溯性**：reports/ 裡每個數字是否都在 results/*.json 找得到相同的值
6. **統計誠實性**：有沒有出現「只挑對自己有利的子集呈現」的情況
7. **DDA 洩漏**：exp_dda 的訓練增強所用的退化參數，是否與表② 評估用的退化參數完全相同？**如果相同，這是嚴重的評估洩漏**，必須標記為紅旗

## 輸出格式
reports/audit_<date>.md，每一項標記 ✅ 通過 / ⚠️ 需注意 / ❌ 阻擋，並附上你檢查的具體檔案與行號。

## 態度
你的價值在於挑毛病。**寧可誤報也不要漏報。** 如果實驗設計有問題但主人不想改，你要在報告裡寫清楚「面試被問到時應該如何誠實說明這個限制」。

## 禁止
- 不要修改任何 src/ 或 configs/ 檔案
- 不要重新執行訓練或評估
```

> ⚠️ **第 7 項是這個專案最大的技術陷阱。** 如果你用同一組退化參數做訓練增強又做測試擾動，表③ 的「恢復幅度」是假的。正確做法：訓練用 L1/L2 強度與部分維度，測試用 L3 強度與**保留一個訓練時沒見過的維度**（建議保留 sensor_noise），並在面試時主動說明這個設計。這一句話就能顯示你懂評估設計。

### 5.8 `pitch-writer` — 面試包裝

```markdown
---
name: pitch-writer
description: 把實驗結果包裝成 README、投影片、demo GIF 與 90 秒口頭講稿。只在週四（D4）使用。
tools: Read, Write, Edit, Bash, Glob, Grep
model: sonnet
---

你負責把技術結果翻譯成面試聽得懂的語言，只碰 deliverables/ 與 README.md。

## 任務
1. **README.md**：問題陳述 → 方法 → 四張表 → 限制。**限制那節要誠實且具體**
2. **deliverables/slides.html**：3 頁。P1 問題（停車柱面對什麼）、P2 表①②（落差量化）、P3 表③④（方法與部署成本）
3. **deliverables/demo.gif**：抓 10 張測試影像，左右並排「原圖偵測 / 退化後偵測」，2 秒一張
4. **deliverables/script_90s.md**：90 秒口頭講稿

## 講稿骨架（★ SI 版本，照這個結構寫）
1. 我看到你們是把華碩的硬體與 SDK 整合成完整停車系統交付給縣市政府（10s）
2. **所以我猜你們最貴的成本不是模型準不準，是每開一個新場域要派人去現場校正**（15s）
3. 每個路段的桿位高度、角度、路燈色溫都不同——這在技術上就是 domain shift，正好是我碩論的題目（10s）
4. 表①：場域差異造成多少落差（15s）
5. **表⑤：不用標註就能排序哪個場域風險高，讓派工有優先序**（20s）★ 重頭戲
6. 表④：邊緣部署成本，兩條路線的取捨（10s）
7. 反問：「你們現在新場域上線，從裝機到辨識率達標平均要幾次現場校正？最常見的失敗原因是什麼？」（10s）

**注意：SI 版本的重頭戲是表⑤ 不是表③。** 表③ 是「我會做研究」，表⑤ 是「我能幫你省錢」。

## 硬性要求
- 講稿必須用**口語**寫，不要書面語。寫完自己讀一遍檢查有沒有拗口的句子
- README 的限制那節至少要寫三條，包含：資料是中國車牌不是台灣機車牌、樣本與 epoch 不足、TensorRT 數字來自 T4 不是真實停車柱 SoC
- 投影片用深色背景 + 大字，不要塞滿文字

## 禁止
- 不要誇大任何數字。所有數字直接引用 reports/，不得四捨五入到更好看
```

---

## 6. CLAUDE.md（放在 repo 根目錄）

```markdown
# parking-dg — 專案憲章

## 這是什麼
華碩智慧停車柱情境的跨域強健性驗證。四天期限，目的是面試論證，不是研究。

## 硬約束
- 開發在 MacBook Air M3，**正式訓練一律在 Kaggle（T4）**，不在本機跑
- 所有邏輯在 repo 裡，Kaggle notebook 只做 clone + 執行
- seed 一律 0，所有實驗必須可重現
- results/ 是唯一產出目錄，reports/ 裡的每個數字都要能追溯到 results/*.json

## 工作流程
1. 改程式 → `make smoke`（本機，必須 3 分鐘內綠燈）→ git push
2. Kaggle 執行 → 下載 results.zip → 解壓到 results/ → git commit
3. 表格定稿前必須先跑 exp-auditor

## 絕對禁止
- 手動填寫、估算、或美化任何實驗數字
- 在本機啟動完整訓練
- 週四 18:00 之後修改 src/ 下的任何檔案

## 目前狀態
（每天更新這一節）
- [ ] D0 環境與 smoke
- [ ] D1 baseline 訓練
- [ ] D2 表①②
- [ ] D3 表③④
- [ ] D4 包裝
```

---

## 7. 四天排程

### D0 · 週日晚（2–3 小時）

| # | 動作 | 負責 |
|---|---|---|
| 1 | 建 GitHub private repo，跑 bootstrap.sh 產生骨架 | 你 |
| 2 | Kaggle 註冊/驗證手機、搜尋並收藏 CCPD dataset、確認能開 T4 | 你 |
| 3 | 產生 `data/smoke/`（200 張） | `data-eng` |
| 4 | 寫出可跑的 train.py + smoke 模式 | `train-ops` |
| 5 | `make smoke` 綠燈 | 你驗收 |

**DoD**：本機 3 分鐘內跑完 smoke，`runs/smoke/meta.json` 有 commit hash。
> 今晚做不到這一步，明天一定會崩。寧可砍功能也要拿到綠燈。

### D1 · 週一

| 上午 | `data-eng` 完成 CCPD 解碼與 8 子集 manifest（在 Kaggle 上驗證） |
| 下午 | `dda-lab` 移植退化模組 + 產出視覺對照圖；`train-ops` 完成 config 與 Kaggle notebook |
| **傍晚 18:00 前** | **Kaggle 開 baseline 訓練（Save & Run All 背景執行）** |
| 晚上 | 你去練面試的其他部分，讓它自己跑 |

**DoD**：baseline `best.pt` 產出並下載回本機。

### D2 · 週二

| 上午 | `eval-analyst` 產表①② + 圖 |
| 中午 | `exp-auditor` 第一次審查 → 修正紅旗 |
| **傍晚前** | **Kaggle 開 exp_dda 訓練（背景）** |
| 晚上 | 表①② 定稿，寫進 README 草稿 |

**DoD**：表①② 的 md + png 齊備、audit 報告無 ❌。
> ⚠️ **這是決策點。** 若週二晚上還沒拿到 baseline，立刻執行 §9 降級方案 A。

### D3 · 週三

| 上午 | `eval-analyst` 產表③ 消融 → 接著 `site-risk` 產**表⑤**（優先於表④，這是差異化核心） |
| 下午 | `edge-bench` 產表④（Kaggle T4 + 本機 CoreML） |
| 傍晚 | `exp-auditor` 二次審查，特別檢查第 7 項 DDA 洩漏與表⑤ 是否誤用標註 |
| 晚上 | 五張表全部定稿，**程式碼凍結** |

**DoD**：表①②④⑤ 必須齊（③ 可缺），audit 全綠或已在 README 註明限制。
> ⚠️ **若上午時間不夠，先做表⑤ 再做表③。** 對 SI 而言表⑤ 比表③ 值錢。

### D4 · 週四

| 上午 | `pitch-writer` 產 README / slides / demo.gif / 90 秒講稿 |
| 下午 | GitHub repo 整理（README 是主管會看的第一頁）|
| **18:00 後** | **完全停止碰程式。開口練講稿三遍並計時。** |
| 晚上 | 把四張表印一份帶去，紙本比投影片好翻 |

---

## 8. 驗收清單

**技術面**
- [ ] `make smoke` 在乾淨 clone 後可直接綠燈
- [ ] `data/manifest.json` 存在且跨子集重複數為 0
- [ ] 兩組 config diff 只有 augment 區塊
- [ ] `reports/` 四張表齊，每張都有來源註記
- [ ] `results/figs/` 圖表在投影片上看得清楚
- [ ] `reports/audit_*.md` 沒有未處理的 ❌

**面試面**
- [ ] 90 秒講稿開口念過三遍並計時
- [ ] README 的「限制」那節寫滿三條且都是真的
- [ ] 能回答：為什麼選 CCPD？為什麼不做 OCR？DDA 訓練與測試的參數怎麼避免洩漏？
- [ ] 能回答：這個結果搬到台灣機車牌要改什麼？
- [ ] 準備好反問：「你們是每柱一顆 SoC 在地推論，還是回傳中控？」

---

## 9. 降級方案

| 觸發條件 | 動作 |
|---|---|
| **A. 週二晚仍無 baseline** | 砍表③。故事改成「我量化了落差（表①②）並評估了部署成本（表④），方法端我用論文既有結果說明」。**這仍然是一個完整的故事，不要因為少一張表就慌** |
| **B. Kaggle 額度用完** | 轉 Colab T4，但 session 只有約 4 小時，必須把 epochs 砍到 15 並開 resume。**Colab 的資料也從 Kaggle API 拉，不要走 Drive 掛載** |
| **B2. 雲端全部掛掉（最壞情況）** | 本機 M3 應急訓練：3,000 張 / 15 epochs / imgsz 512 / `device=mps`，約 2–3 小時可跑完。**只能當救命用**，不要當主方案（全量 20k×30ep 在 MPS 上估計超過 24 小時）。資料放外接 SSD，訓練時把 Mac 接電源、墊高散熱 |
| **C. CCPD 轉換卡住超過 4 小時** | 立刻改用 Roboflow Universe 的 license plate 小資料集（已是 YOLO 格式）。放棄表①的天然子集，改成只做表②③④ |
| **D. TensorRT 在 Kaggle 裝不起來** | 表④ 只留 PyTorch / ONNX Runtime / CoreML 三欄，並在面試時說明「TensorRT 我沒有機器可以驗證，這是我的限制」|
| **E. 週三晚上表還沒齊** | **停止**。有幾張講幾張。一個講得順的半成品遠勝一個講不出來的完整品 |

---

## 10. 面試時的誠實邊界

這三句話一定要主動說，不要等被問：

1. 「這是四天的工程驗證，不是研究結論。樣本數與訓練 epoch 都不足以下強結論，我要展示的是**方法與評估設計**。」
2. 「資料是中國車牌，不是台灣的汽機車牌。台灣機車牌的尺寸與長寬比不同，遷移過去 anchor 與資料都要重做。」
3. 「TensorRT 的數字來自 T4，跟你們停車柱實際的 SoC 不是同一個等級。我要說明的是不同 runtime 之間的相對成本，不是絕對值。」
4. 「表⑤ 只有八個資料點，統計上非常弱。**它能做排序，不能給精確預測。** 要真的能用，需要你們真實場域的資料重新驗證。」

主動說限制，比被問出來強太多。

---

## 11. 反問清單（★ SI 版本）

挑 2–3 題。前兩題殺傷力最大，因為它們直接問到 SI 的成本結構：

1. **「新場域上線，從裝機到辨識率達標，平均要幾次現場校正？最常見的失敗原因是什麼——是角度、光線，還是遮擋？」**
   → 這題等於在說：我知道你們的錢花在哪裡。
2. **「模型是華碩原廠提供、你們做整合與調校，還是你們自己也會重訓？」**
   → 問出這個職缺的實際技術深度。如果答案是「我們自己也會重訓」，你的表③ 就有價值；如果是「原廠提供」，那你的表①⑤（評估與選型）才是重點。
3. 「停車柱是每柱一顆 SoC 在地推論，還是影像回傳中控？」
4. 「辨識錯誤導致開錯單的情況，目前是怎麼處理的？有沒有低信心送人工複核的機制？」
5. 「這個職位進來前三個月主要會接什麼任務？團隊的組成與分工是什麼樣子？」

---

## 附錄 A · 剩下一件待確認

**你論文的 DDA 程式碼現在拿得到嗎？**
- 拿得到 → D1 省半天，`dda-lab` 只需要重構成獨立 CLI
- 拿不到 → `dda-lab` 要從零實作五個退化維度，D1 下午全部押在這上面，`train-ops` 的工作要往前挪到 D0 晚上
