# 履歷與口頭介紹素材

所有數字都可以在 README「詳細數字與出處」找到對應的 `results/*.json`。

## 履歷條列（中文，挑 3–4 條）

**邊緣車牌偵測：跨場域強健性與部署驗證**｜PyTorch · YOLO11 · ONNX Runtime · TensorRT · Kaggle/Colab T4 · GitHub Actions

- 發現 mAP@0.5（0.995）已飽和、掩蓋場域落差；改用 mAP@0.5:0.95 在 8 個 CCPD 場域子集量化落差，過亮／過暗場域下降 37%（0.759 → 0.478）
- 設計物理退化資料增強（光照、模糊、降解析度），在真實困難場域提升 mAP@0.5:0.95 +0.039（DB）／+0.036（Blur），對訓練未見過的最強雨、感測器雜訊分別 +0.072／+0.123（單一 seed）；測試擾動改用第三方套件，與訓練增強不共用參數
- 比較 PyTorch／ONNX Runtime／TensorRT 的 FP32／FP16／INT8 部署：TensorRT FP16 在 T4 加速 3.4–4.05×、mAP@0.5:0.95 變化在 0.002 以內；同時量測量化後精度，抓出「CPU 上速度最快但 mAP 歸零」的 ONNX INT8 設定
- 建立不需標註的場域風險預檢（backbone 特徵 Fréchet 距離），與實際精度的 Spearman ρ 在 8 個真實子集為 −0.88、全部 24 個條件為 −0.59，附 bootstrap 信賴區間與敏感度分析，用來抓明顯失效的場域，並包成 CLI 與 Gradio demo
- 建立可重現的雲端 GPU 管線：同一個 notebook 支援 Colab 與 Kaggle，以 Kaggle API 自動推送訓練；換平台重跑表① baseline 評估，與原始結果在報告的每一位小數都一致；pytest 端到端測試 + GitHub Actions CI

## Resume bullets (English)

**Edge License-Plate Detection: Cross-Domain Robustness & Deployment** | PyTorch · YOLO11 · ONNX Runtime · TensorRT · GitHub Actions

- Showed that a saturated mAP@0.5 (0.995) hid a 37% domain gap; quantified robustness across 8 CCPD sub-domains with mAP@0.5:0.95 (0.759 → 0.478 on over/under-exposed plates)
- Designed physics-based degradation augmentation; improved mAP@0.5:0.95 by +0.039 / +0.036 on two hard real domains (exposure, blur) and by +0.072 / +0.123 on the strongest unseen rain / sensor-noise corruptions (single seed), evaluated with a third-party test-time perturbation protocol that shares no parameters with training
- Benchmarked PyTorch, ONNX Runtime and TensorRT at FP32/FP16/INT8: TensorRT FP16 gave a 3.4–4.05× speed-up on T4 with mAP@0.5:0.95 within 0.002 on 500-image val/hard subsets; accuracy-aware benchmarking caught an ONNX INT8 export that was the fastest CPU option but scored 0 mAP
- Built a label-free site-risk check from backbone feature Fréchet distance (Spearman ρ = −0.88 vs. true mAP on 8 real sub-domains, −0.59 over all 24 conditions, with bootstrap CIs) to flag clearly failing sites, shipped as a CLI and Gradio demo
- Reproducible cloud-GPU pipeline (Colab + Kaggle API automation), re-running the baseline evaluation on a second platform reproduced the original metrics to every reported digit, end-to-end pytest and CI

## 30 秒開場

「這個專案從一個看起來已經做完的模型開始：車牌偵測 mAP@0.5 是 0.995。我發現這個指標已經飽和，換成嚴格的 mAP@0.5:0.95，過亮過暗的場域其實掉了 37%。接著我做了三件事：第一，用物理退化增強，讓最難的 DB 場域補回約 14% 的落差、Blur 也提升，訓練沒看過的強雨和強雜訊也變好，不過只跑了一個 seed；第二，比較了三種 runtime 的部署成本，TensorRT FP16 快約 4 倍、精度幾乎不變，也抓到一個在 CPU 上最快、但精度歸零的 INT8 設定；第三，做了一個不需要標註、就能先找出明顯失效場域的工具。每個數字都能追溯到結果檔，限制也都寫在報告裡。」

## 面試官可能追問

見 [interview-notes.md](interview-notes.md)。最可能被問的三個：只有一個 seed、環境也不同，改善是真的嗎？INT8 為什麼歸零？無標註指標靠得住嗎？筆記裡都有答案，重點是**主動說限制**。還有兩題要先準備好：
- **「不重訓、只在推論時加 CLAHE 不是更好嗎？」** 對，它在真實子集的平均 Δ（+0.016）比 strong（+0.011）高，但 16 個合成擾動裡有 13 個變差。這是取捨，不是誰全面勝出
- **「雨／雜訊 L3 的改善算泛化嗎？」** 不能完全算。訓練增強裡的模糊、降解析度是低通操作，本身可能就有助於抗雜訊；而且這裡挑的是最強的 L3 等級

另外 FN（遠／近距離）沒有改善，筆記沒寫原因，被問到就老實說「沒有做原因分析」，不要臨場編理由（增強裡其實有降解析度，所以「沒涵蓋尺度」這種說法站不住）。
