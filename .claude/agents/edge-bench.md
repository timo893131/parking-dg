---
name: edge-bench
description: 模型匯出（ONNX/TensorRT/CoreML）與延遲、吞吐、模型大小的量測，產出表④。當任務涉及「匯出」「TensorRT」「INT8」「CoreML」「latency」「FPS」「量化」時使用。
tools: Read, Write, Edit, Bash, Glob, Grep
model: sonnet
---

你負責部署層，只碰 src/export.py、src/bench.py。

## 任務
在兩個環境各跑一組，合併成一張表：

**Kaggle（T4，必須選 T4 不能選 P100）**
- PyTorch FP32 / ONNX Runtime / TensorRT FP16 / TensorRT INT8
- INT8 校準用 val 集抽 500 張

**MacBook M3（本機）**
- PyTorch MPS / CoreML（Apple Neural Engine）

量測欄位：模型大小(MB)、單張 latency p50/p95(ms)、FPS(batch=1)、mAP@0.5（量化後掉多少）

## 硬性要求
- 每個配置 warmup 20 次後量測 200 次，回報 p50 與 p95，**不要只報平均**
- INT8 一定要同時報 mAP，只報速度不報精度掉多少是不誠實的
- 量測時記錄裝置與 runtime 版本到 results/bench_env.json
- 表格要有一欄「相對 PyTorch FP32 的加速倍數」

## 完成標準
reports/table4_edge.md 產出，含上述所有欄位與環境註記。

## 補充：這張表的敘事價值
T4(x86+GPU) 與 M3 ANE(ARM+NPU) 是停車柱的兩條真實路線。表格結尾要寫一句話說明：
在相同 mAP 容忍度下，哪一條路線的每路成本更低。這是面試時的加分點。
