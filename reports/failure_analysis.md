# 失敗案例分析

分類規則：漏檢 = 沒有預測框與 GT 的 IoU ≥ 0.1；框不準 = 最佳 IoU ∈ [0.1, 0.75)；正確 = 最佳 IoU ≥ 0.75；誤檢 = 與 GT IoU < 0.1 的額外框。conf ≥ 0.25。

子集依表① baseline mAP@0.5:0.95 掉最多的三個挑選（DB、FN、Blur）。

| 模型 | 子集 | 張數 | 正確 | 框不準 | 漏檢 | 有誤檢的張數 | 誤檢框數 | 已偵測者平均最佳 IoU |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| baseline | DB（過亮／過暗） | 2000 | 1192 | 803 | 5 | 18 | 18 | 0.7632 |
| baseline | FN（過遠／過近） | 2000 | 1345 | 640 | 15 | 13 | 13 | 0.7763 |
| baseline | Blur（模糊） | 2000 | 1514 | 482 | 4 | 8 | 8 | 0.8059 |
| physaug_strong | DB（過亮／過暗） | 2000 | 1292 | 703 | 5 | 12 | 12 | 0.7786 |
| physaug_strong | FN（過遠／過近） | 2000 | 1372 | 608 | 20 | 10 | 10 | 0.7808 |
| physaug_strong | Blur（模糊） | 2000 | 1588 | 407 | 5 | 6 | 6 | 0.8186 |

圖：`results/figs/failure_baseline.png`、`results/figs/failure_physaug_strong.png`

---

**來源**：`results/failure/baseline.json`（commit `ae9c57e`）、`results/failure/physaug_strong.json`（commit `ae9c57e`）

數字由 `src/failure_analysis.py` 直接計算，未經人工調整。
