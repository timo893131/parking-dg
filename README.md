# 邊緣車牌偵測：跨場域強健性、部署成本與無標註風險預檢

> 一個 YOLO11n 車牌偵測器在標準條件下 mAP@0.5 = 0.995。這個專案量化它換到暗光、遠距、模糊等真實困難場域後掉了多少分，用有根據的方法嘗試補回來，量測部署到邊緣裝置的速度與精度代價，並且在**不需要標註**的情況下預判新場域的風險。

![CI](https://github.com/timo893131/parking-dg/actions/workflows/ci.yml/badge.svg)

## 結果亮點

| | 數字 | 出處 |
|---|---|---|
| **「0.995」藏住了場域落差** | 標準條件 mAP@0.5 = 0.995，看起來已經飽和；換成 mAP@0.5:0.95 後，從 Base 0.759 掉到 DB（過亮／過暗）**0.478（−37%）** | `results/baseline_eval.json`（commit `e675fa8`）→ [表①](reports/table1_domain_gap.md) |
| **低光是最致命的退化** | 第三方擾動「低光 L3」下 mAP@0.5:0.95 從 L0 的 0.671 掉到 **0.126**（−81%）；霧 L3 仍有 0.638 | `results/baseline_degradation.json`（commit `17a9c87`，Colab T4）→ [表②](reports/table2_degradation.md) |
| **INT8 讓 CPU 推論快 2.2 倍** | 4 核 Xeon CPU：PyTorch FP32 p50 32.4 ms → ONNX Runtime INT8 **14.5 ms（2.23×）**，模型 5.45 → 3.20 MB。量化後精度在 Colab 量測，見表④ | `results/edge/baseline_cpu_local.json`（commit `d4bc447`）→ [表④](reports/table4_edge.md) |

> 表③（強健性訓練）、表④ 的 TensorRT 與量化後精度、表⑤（風險預檢）的**程式、測試和 Colab 流程已經完成，數字要等 Colab 跑完才會有**。在那之前，報告裡一律寫「未測」，不放任何估計值。

## 問題

停車場與路邊的車牌辨識，每個安裝點就是一個新的「場域」：桿位高度、拍攝角度、路燈色溫、天候都不一樣。模型在驗收資料上表現漂亮，到了現場卻可能準確率不足，而且只能靠派人去現場標註、校正才發現問題。這個專案要回答四個問題：

1. 換場域後**掉多少**？哪種條件最傷？（表①②）
2. 能不能**用有根據的方法補回來**？補回來的部分在**沒看過的真實資料**上也成立嗎？（表③）
3. 部署到邊緣裝置，**速度與精度怎麼取捨**？（表④）
4. **不標註**的情況下，能不能事先判斷新場域的風險高不高？（表⑤）

## 方法

| 環節 | 做法 | 為什麼 |
|---|---|---|
| 資料 | CCPD2019：Base 抽 20k 張訓練、2k 張驗證；8 個官方子集（DB／FN／Rotate／Tilt／Weather／Blur／Challenge＋Base）各抽 2k 張當測試場域，seed 0 | 官方子集剛好對應真實場域的困難條件 |
| 模型 | YOLO11n，640，30 epochs，seed 0 | 邊緣裝置可負擔的大小 |
| 主要指標 | **mAP@0.5:0.95**；mAP@0.5 為次要指標 | mAP@0.5 在 CCPD 已經飽和（0.95–0.995），看不出差異 |
| 測試擾動（表②） | 第三方 `albumentations`：霧／雨／低光／運動模糊／感測器雜訊 × 3 強度 | 測試用的擾動不是自己設計的，沒辦法調成對自己有利 |
| 強健性訓練（表③） | 3 個設定，每個只改一個因素：物理增強 v1、加強版、CLAHE 低光前處理 | 對準表①掉最多的 DB／FN／Blur |
| 部署（表④） | PyTorch FP32 → ONNX Runtime FP32／INT8（靜態 QDQ、偵測頭保留 FP32 的混合精度）→ TensorRT FP16／INT8（T4） | 每種格式同時報速度與量化後 mAP |
| 風險預檢（表⑤） | 三個無標註指標：信心均值、信心熵、**backbone 特徵分佈與訓練集的 Fréchet 距離**；用 24 個已知條件驗證 Spearman ρ 與 bootstrap CI | 判斷「哪個場域該優先派人去看」 |

## 表①–⑤ 摘要

| 表 | 狀態 | 重點 |
|---|---|---|
| [① 場域落差](reports/table1_domain_gap.md) | ✅ | mAP@0.5:0.95 掉最多的三個子集：DB −37.0%、FN −30.0%、Blur −24.8%；Weather 只掉 −1.4% |
| [② 擾動退化](reports/table2_degradation.md) | ✅ | L0（同一批 300 張實測）0.671；L3 的 mAP@0.5:0.95：低光 0.126、雨 0.430、雜訊 0.509、霧 0.638、運動模糊 0.650。與前一次 Kaggle 執行相比，個別數字差異中位數 0.003、最大 0.025（低光 L3），報告裡有完整比較 |
| [③ 強健性訓練](reports/table3_robustness.md) | ⏳ 程式完成，待 Colab | 判讀規則事先定好：\|Δ\| ≥ 0.01 才算改善或變差；最佳設定只用真實子集挑選 |
| [④ 部署成本](reports/table4_edge.md) | 🟡 CPU 延遲已量；TensorRT 與精度待 Colab | 見上方亮點；偵測頭保留 FP32 的 INT8：21.1 ms（1.53×） |
| [⑤ 風險預檢](reports/table5_site_risk.md) | ⏳ 程式完成，待 Colab | 只有通過驗證（方向正確且 CI 不含 0）的指標才會用來給等級，否則 CLI 不給等級 |

另外還有：[失敗案例分析](reports/failure_analysis.md)（漏檢／框不準／誤檢，待 Colab）、[實驗審查](reports/audit_2026-08-25.md)。

## 圖

| | |
|---|---|
| ![表①](results/figs/baseline_table1_domain_gap.png) | ![表②](results/figs/baseline_table2_degradation.png) |
| 表①：長條是 mAP@0.5:0.95，虛線是 mAP@0.5（已飽和） | 表②：五種擾動 × 三個強度 |
| ![偵測結果](results/figs/baseline_detections_grid.png) | ![擾動下的偵測](results/figs/baseline_perturbation_grid.png) |
| 8 個子集的真實偵測結果 | 霧／低光／運動模糊 L1–L3 下的偵測結果 |

Colab 跑完後會再多出：`results/figs/table3_delta_heatmap.png`（各設定相對 baseline 的 Δ 熱圖）、`failure_<exp>.png`（失敗案例網格）、`site_risk_scatter.png`（表⑤ 散點圖）。

## 架構

```mermaid
flowchart LR
    subgraph Data["資料（Colab 本機磁碟）"]
        CCPD[(CCPD2019<br/>HF 鏡像 / Kaggle)] --> M[ccpd_to_yolo<br/>--from-manifest<br/>逐檔重建同一份切分]
        M --> S[sanity<br/>洩漏檢查]
    end
    subgraph Train["訓練（T4，checkpoint 存 Drive）"]
        S --> B[baseline<br/>YOLO11n 30ep]
        S --> A3["表③ 設定<br/>physaug / strong / clahe<br/>每個只改一個因素"]
    end
    subgraph Eval["評估"]
        B --> T1[表① 8 個真實子集]
        B --> T2[表② albumentations<br/>5 維 × 3 強度]
        A3 --> T3[表③ 真實子集 + 擾動<br/>Δ vs baseline]
        T3 --> F[失敗案例<br/>漏檢 / 框不準 / 誤檢]
    end
    subgraph Deploy["部署與預檢"]
        B --> E[表④ PyTorch / ONNX FP32·INT8<br/>TensorRT FP16·INT8]
        A3 -->|最佳設定| E
        T1 & T2 --> R[表⑤ 無標註指標<br/>vs 實際 mAP]
        R --> CLI[risk_check CLI<br/>Gradio demo]
    end
    T1 & T2 & T3 & E & R --> Z[(results/*.json<br/>唯一數字來源)] --> MD[reports/*.md]
```

## 如何重現

### Colab（正式數字）
打開 [`notebooks/colab_runner.ipynb`](notebooks/colab_runner.ipynb)，選 T4，依序執行。notebook 開頭有一張表，列出每一格要多久、需要你提供什麼：GitHub token 用輸入框貼上，不會被儲存；資料預設從 HF 鏡像下載，免帳號。CCPD 下載到 Colab 本機磁碟，checkpoint 存 Google Drive，斷線後重跑會自動接續。最後一格會打包成一個 zip：

```bash
unzip parking_dg_results_<時間>.zip -d .
```

### 本機（不需要 GPU 或 CCPD）
```bash
pip install -r requirements.txt
```
```bash
make synth && make smoke
```
```bash
make test
```
```bash
pip install -r requirements-demo.txt && python app.py
```
```bash
python -m src.risk_check path/to/new_site_images/
```

`make smoke` 用 200 張合成影像訓練 2 個 epoch，驗證整條管線。`make test` 包含**用合成資料把整本 Colab notebook 從頭到尾執行一次**。GitHub Actions 每次 push 都會跑這些測試。

## 設計決策與取捨

- **主要指標用 mAP@0.5:0.95，不用 mAP@0.5**：mAP@0.5 在 Base 已經是 0.995，各子集之間最多只差 4.5%，看不出場域落差；mAP@0.5:0.95 則差了 37%。DB 子集的 recall 還有 0.95，mAP@0.5:0.95 卻只剩 0.478，代表大部分車牌**有找到但框不準**。這個推論會由失敗案例分析（漏檢／框不準／誤檢）在 Colab 上實際驗證
- **測試擾動用第三方套件，訓練增強自己寫**：表②用 albumentations，表③的增強用 numpy/cv2 自己實作，而且刻意不碰霧、雨、雜訊，保留三個「沒看過」的維度。兩者的參數差異表直接由程式碼產生，寫在表③報告裡
- **一次只改一個因素**：三個設定相對 `configs/base.yaml` 各只改一個欄位；ultralytics 版本也鎖在跟 baseline 相同的 8.4.127
- **判讀規則事先定好**：門檻 0.01、最佳設定只用真實子集挑選、風險 CLI 只採用通過驗證的指標。這些都在看到結果之前就寫進程式
- **換平台不重新抽樣**：Colab 依 `results/ccpd_manifest.json` 逐檔重建切分，少一張就失敗。這同時也驗證了鏡像資料跟原始 CCPD 一致
- **INT8 有兩個版本**：全模型量化最快，但 YOLO 的輸出把框座標（0–640）和類別分數（0–1）放在同一個張量裡，偵測頭量化後可能失準；所以另外做一個偵測頭保留 FP32 的混合精度版本，用一點速度換精度
- **CLAHE 在最終 640×640 輸入上做**：訓練、評估、推論三條路徑一致；部署時這個前處理的延遲也另外列出來
- **notebook 由程式產生**：`tools/build_colab_notebook.py` 是唯一的來源，CI 會檢查兩者是否同步

## 限制

1. **資料是中國車牌（CCPD），不是台灣的汽機車牌**：尺寸、長寬比、字體都不同，遷移過去要重新蒐集資料並驗證
2. **測試子集彼此有重疊**：CCPD 官方子集本來就不互斥，例如同一張圖可能同時屬於 Blur 和 DB，共有 382 個檔案出現在兩個以上的子集。train/val 跟所有測試子集則是零重疊。所以 8 個子集不是獨立樣本，子集之間的比較要打折扣（見 [audit](reports/audit_2026-08-25.md) 第 1 項）
3. **表⑤ 的樣本少，而且彼此不獨立**：8 個真實子集加上 16 個擾動條件，而擾動條件都來自同一批 300 張圖。只能拿來排序，不能預測精確的 mAP；要真的上線，需要用實際場域的少量標註重新驗證
4. **硬體不是停車柱實際用的 SoC**：延遲來自雲端 Xeon CPU 和 Colab T4，比較的是不同 runtime／精度之間的相對成本，不是絕對值
5. **訓練規模與重複次數有限**：每個設定 30 epochs、預設只跑 1 個 seed（第二個 seed 是選用的）。差異接近門檻 0.01 的結果不應該解讀
6. **跨平台環境不同**：baseline 在 Kaggle 訓練（torch 2.10），表③在 Colab 訓練。ultralytics 版本已經鎖定一致；也做了平台重現性檢查（同一顆權重在 Colab 重跑表①）
7. **本環境沒有 CCPD**：CPU 上的 INT8 模型是用亂數影像校正的，只拿來量延遲；量化後的精度一律在 Colab 用 train 子集校正後量測

## Repo 結構

```
src/            資料、訓練、評估（表①②③）、增強、部署量測（表④）、風險預檢（表⑤）、失敗分析、打包
configs/        base.yaml + 每個實驗只覆寫一個欄位
notebooks/      colab_runner.ipynb（主要）、KAGGLE_RUNNER.md（baseline 當時的紀錄）
tools/          notebook 產生器
results/        唯一的數字來源（json / csv / png）
reports/        表格（每張都附上來源檔與 commit）
tests/          單元測試 + notebook 端到端測試
app.py          Gradio demo
docs/           面試追問筆記
```
