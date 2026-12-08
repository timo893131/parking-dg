# 資料集健檢報告

資料集：`workspace/ds_synth`　seed：0

## 1. 各 split 統計

| split | 影像數 | 框數 | 跳過 | 越界(已 clip) | 平均框面積比 |
|---|---:|---:|---:|---:|---:|
| train | 160 | 160 | 0 | 0 | 0.01296 |
| val | 40 | 40 | 0 | 0 | 0.01160 |
| test_base | 40 | 40 | 0 | 0 | 0.01318 |
| test_blur | 40 | 40 | 0 | 0 | 0.01363 |
| test_challenge | 40 | 40 | 0 | 0 | 0.01393 |
| test_db | 40 | 40 | 0 | 0 | 0.01190 |
| test_fn | 40 | 40 | 0 | 0 | 0.01253 |
| test_rotate | 40 | 40 | 0 | 0 | 0.01345 |
| test_tilt | 40 | 40 | 0 | 0 | 0.01314 |
| test_weather | 40 | 40 | 0 | 0 | 0.01256 |

## 2. 跨 split 洩漏檢查

✅ train / val / test_base 與所有其他 split 兩兩互斥，重複檔名數為 0。

## 3. 標註格式抽查（每個 split 抽 50 筆）

| split | 檢查數 | 格式錯誤 | 數值越界 |
|---|---:|---:|---:|
| test_base | 40 | 0 | 0 |
| test_blur | 40 | 0 | 0 |
| test_challenge | 40 | 0 | 0 |
| test_db | 40 | 0 | 0 |
| test_fn | 40 | 0 | 0 |
| test_rotate | 40 | 0 | 0 |
| test_tilt | 40 | 0 | 0 |
| test_weather | 40 | 0 | 0 |
| train | 50 | 0 | 0 |
| val | 40 | 0 | 0 |

## 結論
✅ **通過，可以開始訓練。**
