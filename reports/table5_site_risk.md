# 表⑤ 場域風險預檢（無標註代理指標）

**未測。** 這份報告由 `python -m src.risk` 產生，需要真實 CCPD 與表②（含 L0 實測）的結果，請執行
`notebooks/colab_runner.ipynb` 的 Cell 7 與 Cell 13。目前 repo 裡沒有任何表⑤的數字。

設計（非結果）：
- 三個無標註指標：`conf_mean`、`conf_entropy`、`feat_fd`（backbone 特徵分佈與訓練集參考分佈的 Fréchet 距離）
- 驗證：表①的 8 個真實子集 + 表②的 16 個擾動條件，與實際 mAP@0.5:0.95 做 Spearman ρ，附 bootstrap 95% 信賴區間；
  分「全部／只有真實／只有擾動」三組各報一次
- 三個指標全部呈現；相關性弱或方向相反時照實寫
- CLI：`python -m src.risk_check <資料夾>`，只在有指標通過驗證（方向正確且 CI 不含 0）時才給風險等級
