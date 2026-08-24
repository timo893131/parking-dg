---
description: 每日站會 — 依 PROJECT_PLAN.md §7 的四天排程，盤點今天該派哪些 agent、檢查前一天的 DoD
---

1. 讀 `CLAUDE.md` 的「目前狀態」清單，判斷現在是 D0/D1/D2/D3/D4 中的哪一天
2. 對照 `PROJECT_PLAN.md` §7 的排程表，列出：
   - 今天該完成的 DoD（Definition of Done）
   - 對應要派工的 agent（見 §5.0 角色分配總表）
   - 前一天若有未達成的 DoD，先處理，並判斷是否要觸發 §9 降級方案
3. 用 plan mode 提出今天的派工順序給使用者確認，**不要自己直接開始跑訓練或大量改動**
4. 若使用者確認，逐一呼叫對應 agent；每個 agent 完成後簡短回報其輸出檔案路徑
5. 收工前，更新 `CLAUDE.md` 的「目前狀態」清單
