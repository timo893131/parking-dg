# 資料集健檢報告

資料集：`/kaggle/working/ds`　seed：0

## 1. 各 split 統計

| split | 影像數 | 框數 | 跳過 | 越界(已 clip) | 平均框面積比 |
|---|---:|---:|---:|---:|---:|
| train | 20000 | 20000 | 0 | 0 | 0.02985 |
| val | 2000 | 2000 | 0 | 0 | 0.02995 |
| test_base | 2000 | 2000 | 0 | 0 | 0.02979 |
| test_blur | 2000 | 2000 | 0 | 0 | 0.02824 |
| test_challenge | 2000 | 2000 | 0 | 0 | 0.01929 |
| test_db | 2000 | 2000 | 0 | 0 | 0.04103 |
| test_fn | 2000 | 2000 | 0 | 0 | 0.06163 |
| test_rotate | 2000 | 2000 | 0 | 0 | 0.04663 |
| test_tilt | 2000 | 2000 | 0 | 0 | 0.05194 |
| test_weather | 2000 | 2000 | 0 | 0 | 0.03539 |

## 2. 跨 split 洩漏檢查

| split A | split B | 重複數 |
|---|---|---:|
| test_blur | test_challenge | **49** |
| test_blur | test_db | **80** |
| test_blur | test_fn | **16** |
| test_blur | test_rotate | **1** |
| test_blur | test_tilt | **4** |
| test_blur | test_weather | **1** |
| test_challenge | test_db | **29** |
| test_challenge | test_fn | **25** |
| test_challenge | test_rotate | **21** |
| test_challenge | test_tilt | **4** |
| test_db | test_fn | **19** |
| test_db | test_rotate | **6** |
| test_db | test_tilt | **19** |
| test_fn | test_rotate | **20** |
| test_fn | test_tilt | **31** |
| test_fn | test_weather | **2** |
| test_rotate | test_tilt | **59** |

❌ **有洩漏。表① 在修好之前不具意義。**

## 3. 標註格式抽查（每個 split 抽 50 筆）

| split | 檢查數 | 格式錯誤 | 數值越界 |
|---|---:|---:|---:|
| test_base | 50 | 0 | 0 |
| test_blur | 50 | 0 | 0 |
| test_challenge | 50 | 0 | 0 |
| test_db | 50 | 0 | 0 |
| test_fn | 50 | 0 | 0 |
| test_rotate | 50 | 0 | 0 |
| test_tilt | 50 | 0 | 0 |
| test_weather | 50 | 0 | 0 |
| train | 50 | 0 | 0 |
| val | 50 | 0 | 0 |

## 結論
❌ **未通過，先修好上面的問題。**
