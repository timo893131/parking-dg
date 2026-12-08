# 邊緣車牌偵測：跨場域強健性、部署成本與無標註風險預檢

> 車牌偵測模型在驗收資料上 mAP@0.5 = 0.995，看起來「已經做完」。這個專案追問三件事：**換到真實的困難場域會掉多少？能不能補回來？部署到邊緣裝置要付出什麼代價？** 並做了一個**不需要標註**就能預判新場域風險的工具。

![CI](https://github.com/timo893131/parking-dg/actions/workflows/ci.yml/badge.svg)
![Python](https://img.shields.io/badge/Python-3.11%E2%80%933.13-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?logo=pytorch&logoColor=white)
![YOLO11](https://img.shields.io/badge/Ultralytics-YOLO11n-111F68)
![ONNX Runtime](https://img.shields.io/badge/ONNX%20Runtime-INT8%20%2F%20FP32-005CED?logo=onnx&logoColor=white)
![TensorRT](https://img.shields.io/badge/TensorRT-FP16%20%2F%20INT8-76B900?logo=nvidia&logoColor=white)
![Gradio](https://img.shields.io/badge/Gradio-demo-F97316)

![總覽](results/figs/showcase.png)

## 一分鐘看懂

| | 發現 | 數字 |
|---|---|---|
| 🔍 | **飽和的指標會藏住問題**：mAP@0.5 各場域都在 0.949–0.995，改用 mAP@0.5:0.95 才看到過亮／過暗場域掉了 37% | 0.759 → **0.478** |
| 🛠️ | **物理增強訓練有效**：自己實作的光照／模糊／解析度增強，讓過亮／過暗（DB）、模糊（Blur）兩個真實場域與兩種「訓練時沒看過」的退化在最強等級都提升；FN、Weather 沒有改善，DB 只補回約 14% 落差，單一 seed | DB **+0.039**、Blur **+0.036**；雨 L3 **+0.072**、雜訊 L3 **+0.123** |
| ⚡ | **TensorRT FP16 約 4 倍快、精度幾乎不變**：T4 上模型前向 8.05 → 1.99 ms（engine 檔 51 MB） | **3.40–4.05×**，val／DB 各 500 張 mAP 變化 ≤ 0.002 |
| 🧪 | **只看速度會選錯格式**：ONNX 全模型 INT8 是 CPU 上最快的格式，但實測 mAP 直接歸零；TensorRT INT8 在 val 幾乎不掉，DB 場域卻掉 0.033–0.083 | INT8 mAP **0.000** |
| 📡 | **不用標註預判場域風險**：用 backbone 特徵分佈與訓練集的距離，抓得到明顯失效的場域；不主張能排序輕微退化 | Spearman ρ：真實子集（n=8）**−0.88**、全部 24 條件 −0.59 |

## 用到的技術

| 領域 | 工具與做法 |
|---|---|
| 模型訓練 | PyTorch、Ultralytics YOLO11n、config 驅動的訓練管線（每個實驗只覆寫一個欄位）、checkpoint 續跑 |
| 資料 | CCPD2019（8 個官方場域子集）、manifest 逐檔重建切分、train／test 洩漏檢查 |
| 強健性 | 第三方 `albumentations` 做測試擾動（5 種 × 3 強度）；numpy／OpenCV 自寫訓練增強與 CLAHE，兩者刻意分開避免洩漏 |
| 邊緣部署 | ONNX 匯出、ONNX Runtime 靜態 INT8 量化（QDQ；另一版偵測頭保留 FP32 的部分量化）、TensorRT FP16／INT8 engine、延遲 p50／p95 量測 |
| 無標註預檢 | backbone 特徵的 Fréchet 距離、信心分數統計、Spearman ρ ＋ bootstrap 信賴區間、敏感度分析；包成 CLI |
| 雲端 GPU | Kaggle／Colab T4：用 Kaggle API 自動推送 kernel（程式碼以 git bundle 打包成 private dataset，kernel 裡不需要 GitHub token），一個 notebook 兩個平台共用 |
| 工程品質 | `pytest`（含用合成資料把整本 notebook 跑完的端到端測試）、GitHub Actions CI、Gradio demo、所有報告由程式從 JSON 產生 |
| 開發流程 | Claude Code 多 agent 分工（資料、訓練、評估、部署、風險預檢），另設唯讀的審查 agent 在表格定稿前檢查洩漏與措辭 |

## 這個專案在意的事

- **數字可追溯**：每個數字都來自 `results/*.json`，報告由程式產生並附上 commit；沒跑的寫「未測」，不估算
- **可重現**：seed 0；換到 Kaggle 重跑表① baseline 評估，與原始結果在報告的每一位小數都一致
- **誠實標出限制**：單一 seed、測試子集彼此有重疊、baseline 與新設定的訓練環境不同、事後才加的分析都有註明（見[限制](#限制)）

## 詳細數字與出處

| | 數字 | 出處 |
|---|---|---|
| **「0.995」藏住了場域落差** | 標準條件 mAP@0.5 = 0.995，看起來已經飽和；換成 mAP@0.5:0.95 後，從 Base 0.759 掉到 DB（過亮／過暗）**0.478（−37%）** | `results/baseline_eval.json`（commit `e675fa8`）→ [表①](reports/table1_domain_gap.md) |
| **低光是最致命的退化** | 第三方擾動「低光 L3」下 mAP@0.5:0.95 從 L0 的 0.671 掉到 **0.126**（−81%）；霧 L3 仍有 0.638 | `results/baseline_degradation.json`（commit `17a9c87`，Colab T4）→ [表②](reports/table2_degradation.md) |
| **物理增強改善了 DB 與 Blur，FN 沒有** | 平均 Δ 最高的訓練設定（物理增強 strong）：DB 0.478 → **0.517（+0.039）**、Blur 0.571 → **0.608（+0.036）**，只補回 DB 與 Base 落差的約 14%（(0.5169−0.4782)／(0.7595−0.4782)，`results/table3/*.json`）；第二難的 FN +0.006 未達門檻、Weather −0.012，7 個非 Base 子集平均只有 +0.011，與第二名差距小於門檻、只有 1 個 seed | `results/table3/*.json`（commit `ae9c57e`，Kaggle T4）→ [表③](reports/table3_robustness.md) |
| **不重訓的測試端 CLAHE 也有效，但有代價** | 同一顆 baseline 只在推論前加 CLAHE：真實子集平均 Δ **+0.016**、8 個子集沒有一個達到「變差」門檻（Base −0.006 在門檻內）；但 16 個合成擾動格裡 13 格變差（雨 L3 −0.060） | 同上 |
| **TensorRT FP16 在 T4 上快 3.4–4 倍、精度不掉** | 只計模型前向（不含讀圖／letterbox／NMS），兩個模型各量一次：PyTorch FP32 p50 約 8 ms → TensorRT FP16 **2.0–2.3 ms（3.40–4.05×，範圍裡含量測雜訊）**，val mAP@0.5:0.95 變化 ≤ 0.001，但 engine 檔 51 MB（PyTorch 權重 5.45 MB）；TensorRT INT8 在 DB 子集掉 **−0.033～−0.083**（val 只掉 −0.0025～−0.0059）；ONNX Runtime 全模型 INT8（靜態 QDQ）**mAP 直接歸零，不可部署** | `results/edge/*_kaggle.json` → [表④](reports/table4_edge.md) |
| **無標註指標能抓到明顯失效的場域** | backbone 特徵分佈距離（feat_fd）與實際 mAP@0.5:0.95：24 個條件 ρ = **−0.586**（95% CI −0.83～−0.20），8 個真實子集 −0.881（CI −1.00～−0.39，點很少）。事後的敏感度分析剔除 2 個崩壞的合成條件（崩壞＝≥10% 圖片完全沒有偵測框；DB 的退化是框不準，不算崩壞）後降到 −0.478，而且剔除後只看合成擾動時 feat_fd 的 CI 含 0、conf_mean 反而更穩。所以只主張「抓得到明顯失效」，其中「完全失效」只由這 2 個合成條件支撐；不主張能排序輕微退化，也沒有哪個指標全面勝出 | `results/site_risk.json`（指標來自 commit `efc4267`；說明文字之後修訂，數字不變）→ [表⑤](reports/table5_site_risk.md) |

所有數字都來自 `results/` 下的 JSON，報告由程式產生。表①② 的審查見 [audit_2026-08-25](reports/audit_2026-08-25.md)，表③④⑤ 與本 README 的審查見 [audit_2026-12-08](reports/audit_2026-12-08.md)；審查指出的限制已寫進各報告。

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
| [③ 強健性訓練](reports/table3_robustness.md) | ✅ | 7 個非 Base 真實子集平均 Δ：strong +0.0107、CLAHE 訓練 +0.0062、v1 −0.0021；不重訓的測試端 CLAHE +0.0159。未見過的退化（表③ 自己的 baseline 欄）：只有 strong 有明顯改善（雨 L3 0.420 → 0.492、雜訊 L3 0.514 → 0.638），v1 的雨 L3 −0.015，CLAHE 訓練兩項都未達門檻；單一 seed。baseline 與新設定的訓練軟體環境不同，報告有列出差異 |
| [④ 部署成本](reports/table4_edge.md) | ✅ | T4：TensorRT FP16 3.40–4.05×、精度幾乎不變；CPU（Kaggle 4 核）：ONNX FP32 1.48–1.50×、偵測頭保留 FP32 的 INT8 1.26–1.32×（val Δ −0.007～−0.008）；全模型 INT8 精度崩壞。範圍 = baseline 與 strong 兩個模型各量一次 |
| [⑤ 風險預檢](reports/table5_site_risk.md) | ✅ | 沒有單一指標全面勝出：全部條件與真實子集以 feat_fd 最強，剔除崩壞條件後只看合成擾動則 conf_mean 較穩（見上方亮點）；conf_entropy 方向相反，原因是模型完全放棄偵測時熵反而變低。CLI 只採用通過驗證（方向正確且 CI 不含 0）的指標 |

另外還有：[失敗案例分析](reports/failure_analysis.md)（DB 子集 2000 張裡，baseline 只有 5 張漏檢、803 張 IoU < 0.75；strong 降到 703 張）、[資料檢查](reports/data_sanity_kaggle.md)、[實驗審查](reports/audit_2026-08-25.md)。

## 圖

| | |
|---|---|
| ![表①](results/figs/baseline_table1_domain_gap.png) | ![表②](results/figs/baseline_table2_degradation.png) |
| 表①：長條是 mAP@0.5:0.95，虛線是 mAP@0.5（已飽和） | 表②：五種擾動 × 三個強度 |
| ![偵測結果](results/figs/baseline_detections_grid.png) | ![擾動下的偵測](results/figs/baseline_perturbation_grid.png) |
| 8 個子集的真實偵測結果 | 霧／低光／運動模糊 L1–L3 下的偵測結果 |

| ![表③](results/figs/table3_delta_heatmap.png) | ![表⑤](results/figs/site_risk_scatter.png) |
| 表③：各設定相對 baseline 的 Δ mAP@0.5:0.95 | 表⑤：無標註指標 vs 實際 mAP，標出崩壞條件 |
| ![失敗案例 baseline](results/figs/failure_baseline.png) | ![失敗案例 strong](results/figs/failure_physaug_strong.png) |
| 失敗案例：baseline | 失敗案例：物理增強 strong |

## 架構

```mermaid
flowchart LR
    subgraph Data["資料（Kaggle / Colab 本機磁碟）"]
        CCPD[(CCPD2019<br/>HF 鏡像 / Kaggle)] --> M[ccpd_to_yolo<br/>--from-manifest<br/>逐檔重建同一份切分]
        M --> S[sanity<br/>洩漏檢查]
    end
    subgraph Train["訓練（Kaggle T4，可續跑）"]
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
        A3 -->|平均 Δ 最高的設定| E
        T1 & T2 --> R[表⑤ 無標註指標<br/>vs 實際 mAP]
        R --> CLI[risk_check CLI<br/>Gradio demo]
    end
    T1 & T2 & T3 & E & R --> Z[(results/*.json<br/>唯一數字來源)] --> MD[reports/*.md]
```

## 如何重現

### Kaggle（表③④ 的正式數字）
`tools/kaggle_run.sh` 把已 push 的 commit 打成 git bundle 上傳成 private dataset，再推一個 T4 kernel 執行同一本 notebook（Kaggle 模式），不需要 GitHub token，也不用開瀏覽器：

```bash
tools/kaggle_run.sh code 0-6,8 exp_physaug,exp_physaug_strong
```
```bash
tools/kaggle_run.sh push
```
```bash
tools/kaggle_run.sh output
```

單一 kernel 最多 12 小時，所以分兩批；第二批用 `code` 的第三個參數把第一批的 `pdg_state.tgz` 帶進去接續。

### Colab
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

- **主要指標用 mAP@0.5:0.95，不用 mAP@0.5**：mAP@0.5 在 Base 已經是 0.995，各子集之間最多只差 4.5%，看不出場域落差；mAP@0.5:0.95 則差了 37%。DB 子集的 recall 還有 0.95，mAP@0.5:0.95 卻只剩 0.478，代表掉分**主要不是漏檢，而是框的精度**。失敗案例分析：DB 子集 2000 張裡只有 5 張漏檢，1192 張框得準（IoU ≥ 0.75），803 張（40%）找到了但 IoU 在 0.1–0.75 之間。0.75 這個切點是自訂的，換切點比例會變
- **測試擾動用第三方套件，訓練增強自己寫**：表②用 albumentations，表③的增強用 numpy/cv2 自己實作，而且刻意不碰霧、雨、雜訊，保留三個「沒看過」的維度。兩者的參數差異表直接由程式碼產生，寫在表③報告裡
- **設定檔一次只改一個因素**：三個設定相對 `configs/base.yaml` 各只改一個欄位；ultralytics 版本也鎖在跟 baseline 相同的 8.4.127。但 baseline 是幾個月前在另一個軟體環境訓練的（python／torch 版本不同），沒有在新環境重訓 baseline 當對照，表③ 報告列出了所有差異
- **判讀規則事先定好**：門檻 0.01、後續分析用哪個設定只看真實子集平均 Δ、風險 CLI 只採用通過驗證的指標。這些都在看到結果之前就寫進程式。看到結果後才加的分析或標示——表⑤ 剔除崩壞條件的敏感度分析、表④ 的「精度崩壞」標示——報告裡都有註明是事後加的
- **換平台不重新抽樣**：Colab 與 Kaggle 都依 `results/ccpd_manifest.json` 逐檔重建切分，少一張就失敗；兩個平台上重跑表①，跟原始評估逐位數一致
- **INT8 有兩個版本**：全模型靜態量化實測 mAP 直接歸零（原因未調查）；偵測頭保留 FP32 的混合精度版本精度正常（val Δ −0.007～−0.008），但在 Kaggle CPU（4 執行緒、onnxruntime 1.30／1.32）上 1.26–1.32× 反而比 ONNX FP32 的 1.48–1.50× 慢；本環境 CPU（onnxruntime 1.29，只量速度）結果相反（4 執行緒 21.1 vs 23.6 ms，1 執行緒 43.8 vs 59.2 ms）。CPU 上兩者的排序隨機器與版本翻轉，沒有跨環境結論，要在目標裝置上實測；GPU 上 TensorRT FP16 明確較好，INT8 都還沒有證明划算
- **CLAHE 在最終 640×640 輸入上做**：訓練、評估、推論三條路徑一致；部署時這個前處理的延遲也另外列出來
- **notebook 由程式產生**：`tools/build_colab_notebook.py` 是唯一的來源，CI 會檢查兩者是否同步

## 限制

1. **資料是中國車牌（CCPD），不是台灣的汽機車牌**：尺寸、長寬比、字體都不同，遷移過去要重新蒐集資料並驗證
2. **測試子集彼此有重疊**：CCPD 官方子集本來就不互斥，例如同一張圖可能同時屬於 Blur 和 DB，共有 378 個檔案出現在兩個以上的子集（386 筆配對，見 `reports/data_sanity_kaggle.md`）。train/val 跟所有測試子集則是零重疊。所以 8 個子集不是獨立樣本，子集之間的比較要打折扣（見 [audit](reports/audit_2026-08-25.md) 第 1 項）
3. **表⑤ 的樣本少，而且彼此不獨立**：8 個真實子集加上 16 個擾動條件，而擾動條件都來自同一批 300 張圖。只能拿來排序，不能預測精確的 mAP；要真的上線，需要用實際場域的少量標註重新驗證
4. **硬體不是停車柱實際用的 SoC**：延遲來自雲端 Xeon CPU 和 T4，比較的是不同 runtime／精度之間的相對成本，不是絕對值；每個延遲都是單次量測
5. **只有 1 個 seed**：表③ 每個設定 30 epochs、只跑 1 個 seed。差異接近門檻 0.01 的結果不應該解讀，strong 跟第二名的差距（0.0045）也在門檻內
6. **baseline 的訓練環境不同**：baseline 2026-08 在 Kaggle 訓練（python 3.12、torch 2.10），表③ 三個設定 2026-12 在 Kaggle 訓練（python 3.13、torch 2.11），硬體同為 T4、ultralytics 同為 8.4.127。沒有新環境的 baseline 對照；三個設定在 Base 子集上都是負的（−0.0036～−0.0049），可能是這個環境差異或隨機性
7. **擾動影像在不同次執行重新生成**：表②、表③、表⑤ 的擾動影像是各自重新生成的（同函式、同 seed，但套件版本不同或未記錄），同一顆 baseline 的 mAP@0.5:0.95 最多差 0.025（mAP@0.5 最多差 0.050）。表③ 內部、表⑤ 內部的比較有效，跨表不要相減
8. **表③ 的「未見過的退化」不完全是泛化證據**：訓練增強裡的模糊與降解析度屬於低通操作，可能本身就對雜訊有幫助；運動模糊與低光則在訓練時看過類似的退化

## Repo 結構

```
src/            資料、訓練、評估（表①②③）、增強、部署量測（表④）、風險預檢（表⑤）、失敗分析、打包
configs/        base.yaml + 每個實驗只覆寫一個欄位
notebooks/      colab_runner.ipynb（主要）、KAGGLE_RUNNER.md（baseline 當時的紀錄）
tools/          notebook 產生器、Kaggle 執行腳本、README 總覽圖（make_showcase_fig.py）
results/        唯一的數字來源（json / csv / png）
reports/        表格（每張都附上來源檔與 commit）
tests/          單元測試 + notebook 端到端測試
app.py          Gradio demo
docs/           面試追問筆記（interview-notes.md）、履歷條列與 30 秒介紹（resume.md）
```
