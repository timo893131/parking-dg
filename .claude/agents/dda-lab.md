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
