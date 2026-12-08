# 履歷與口頭介紹素材

所有數字都可以在 README「詳細數字與出處」找到對應的 `results/*.json`。

## 履歷條列（中文，挑 3–4 條）

**邊緣車牌偵測：跨場域強健性與部署驗證**｜PyTorch · YOLO11 · ONNX Runtime · TensorRT · Kaggle/Colab T4 · GitHub Actions

- 發現 mAP@0.5（0.995）已飽和、掩蓋場域落差；改用 mAP@0.5:0.95 在 8 個 CCPD 場域子集量化落差，過亮／過暗場域下降 37%（0.759 → 0.478）
- 設計物理退化資料增強（光照、模糊、降解析度），在真實困難場域提升 mAP@0.5:0.95 +0.039（DB）／+0.036（Blur），對訓練未見過的雨、感測器雜訊分別 +0.072／+0.123；測試擾動改用第三方套件，避免增強與測試洩漏
- 比較 PyTorch／ONNX Runtime／TensorRT 的 FP32／FP16／INT8 部署：TensorRT FP16 在 T4 加速 3.4–4.05× 且精度不變；同時量測量化後精度，抓出「速度最快但 mAP 歸零」的 ONNX INT8 設定
- 建立不需標註的場域風險預檢（backbone 特徵 Fréchet 距離），與實際精度的 Spearman ρ 達 −0.88（真實子集），附 bootstrap 信賴區間與敏感度分析，並包成 CLI 與 Gradio demo
- 建立可重現的雲端 GPU 管線：同一個 notebook 支援 Colab 與 Kaggle，以 Kaggle API 自動推送訓練；跨平台重跑評估結果逐位數一致；pytest 端到端測試 + GitHub Actions CI

## Resume bullets (English)

**Edge License-Plate Detection: Cross-Domain Robustness & Deployment** | PyTorch · YOLO11 · ONNX Runtime · TensorRT · GitHub Actions

- Showed that a saturated mAP@0.5 (0.995) hid a 37% domain gap; quantified robustness across 8 CCPD sub-domains with mAP@0.5:0.95 (0.759 → 0.478 on over/under-exposed plates)
- Designed physics-based degradation augmentation; improved mAP@0.5:0.95 by +0.039 / +0.036 on two hard real domains (exposure, blur) and by +0.072 / +0.123 on unseen rain / sensor-noise corruptions, with a leakage-free third-party test protocol
- Benchmarked PyTorch, ONNX Runtime and TensorRT at FP32/FP16/INT8: TensorRT FP16 gave a 3.4–4.05× speed-up on T4 with no accuracy loss; accuracy-aware benchmarking caught an INT8 export that was fastest but scored 0 mAP
- Built a label-free site-risk check from backbone feature Fréchet distance (Spearman ρ = −0.88 vs. true mAP on real domains, with bootstrap CIs), shipped as a CLI and Gradio demo
- Reproducible cloud-GPU pipeline (Colab + Kaggle API automation), bit-identical re-evaluation across platforms, end-to-end pytest and CI

## 30 秒開場

「這個專案從一個看起來已經做完的模型開始：車牌偵測 mAP@0.5 是 0.995。我發現這個指標已經飽和，換成嚴格的 mAP@0.5:0.95，過亮過暗的場域其實掉了 37%。接著我做了三件事：第一，用物理退化增強把最難的場域補回一部分，連訓練沒看過的雨和雜訊也變好；第二，比較了三種 runtime 的部署成本，TensorRT FP16 快約 4 倍、精度不變，也抓到一個速度最快但精度歸零的 INT8 設定；第三，做了一個不需要標註、就能先判斷新場域風險高不高的工具。每個數字都能追溯到結果檔，限制也都寫在報告裡。」

## 面試官可能追問

見 [interview-notes.md](interview-notes.md)。最可能被問的三個：只有一個 seed、環境也不同，改善是真的嗎？INT8 為什麼歸零？無標註指標靠得住嗎？筆記裡都有答案，重點是**主動說限制**。另外 FN（遠／近距離）沒有改善，筆記沒寫原因，被問到就老實說「沒有做原因分析」，不要臨場編理由（增強裡其實有降解析度，所以「沒涵蓋尺度」這種說法站不住）。
