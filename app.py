"""Gradio demo：上傳車牌影像 → 偵測框 + 場域風險預檢。純 CPU 可跑。

    pip install -r requirements-demo.txt
    python app.py            # 開 http://127.0.0.1:7860

- 偵測：runs/baseline/weights/best.pt（YOLO11n，CCPD-Base 訓練）
- 風險預檢：src/risk_check.assess()，跟 CLI 同一套規則。需要 results/site_risk.json（表⑤ 驗證結果）
  才會給等級；沒有就只顯示無標註指標，並明講「不給等級」
- 一次上傳多張同一場域的圖，風險判斷才有意義（建議 ≥ 30 張）；單張只能看偵測結果與信心
"""
from __future__ import annotations

import os
from pathlib import Path

import cv2
import numpy as np

from src.risk import FeatureHook
from src.risk_check import assess, load_calibration

ROOT = Path(__file__).resolve().parent
WEIGHTS = Path(os.environ.get("PDG_WEIGHTS", ROOT / "runs" / "baseline" / "weights" / "best.pt"))
CALIB = ROOT / "results" / "site_risk.json"

_model = None


def model():
    global _model
    if _model is None:
        from ultralytics import YOLO

        _model = YOLO(str(WEIGHTS))
    return _model


def run(files, conf_thres: float = 0.25):
    """回傳（標註後影像清單, 風險報告 markdown）。"""
    if not files:
        return [], "請上傳至少一張圖片。"
    m = model()
    calib, ref = load_calibration(CALIB, None)
    hook = FeatureHook(m)
    gallery, max_confs = [], []
    try:
        for f in files:
            path = f if isinstance(f, str) else f.name
            img = cv2.imread(path)
            if img is None:
                continue
            r = m.predict(img, imgsz=640, conf=0.001, device="cpu", verbose=False)[0]
            confs = r.boxes.conf.numpy()
            max_confs.append(float(confs.max()) if len(confs) else 0.0)
            keep = confs >= conf_thres
            vis = img.copy()
            for (x1, y1, x2, y2), c in zip(r.boxes.xyxy.numpy()[keep], confs[keep]):
                cv2.rectangle(vis, (int(x1), int(y1)), (int(x2), int(y2)), (40, 200, 40), 3)
                cv2.putText(vis, f"plate {c:.2f}", (int(x1), max(18, int(y1) - 6)), cv2.FONT_HERSHEY_SIMPLEX,
                            0.7, (40, 200, 40), 2, cv2.LINE_AA)
            gallery.append((cv2.cvtColor(vis, cv2.COLOR_BGR2RGB), f"{Path(path).name}  max conf={max_confs[-1]:.3f}"))
        feats = hook.take()
        feats = feats[-len(max_confs):] if len(feats) > len(max_confs) else feats
    finally:
        hook.close()

    res = assess(np.asarray(max_confs), feats, calib, ref)
    p = res["proxies"]
    md = [f"### 場域風險預檢（{p['n_images']} 張，無標註）"]
    if res.get("level"):
        prim = res["primary"]
        v = res["verdict"][prim]
        md += [f"**風險等級：{res['level']}**",
               f"- 依據：`{prim}`（表⑤ 驗證 ρ={v['rho']:+.2f}，95% CI [{v['ci95'][0]:+.2f}, {v['ci95'][1]:+.2f}]）",
               f"- 最接近的已知條件：" + "、".join(f"{n['condition']}（mAP@0.5:0.95 {n['map50_95']:.3f}）"
                                                   for n in res["neighbors"]),
               f"- 參考 mAP@0.5:0.95 ≈ {res['reference_map50_95']:.3f}（Base 的 {res['reference_ratio_to_base']:.0%}）"]
    else:
        md.append("**風險等級：不給**（理由見下方）")
    md += ["", f"conf_mean = {p['conf_mean']:.4f}｜conf_entropy = {p['conf_entropy']:.4f}｜"
               f"feat_fd = {p['feat_fd']:.3f}" if "feat_fd" in p else
           f"conf_mean = {p['conf_mean']:.4f}｜conf_entropy = {p['conf_entropy']:.4f}｜feat_fd = 未測"]
    md += [f"- ⚠️ {w}" for w in res["warnings"]]
    md += ["", "_只能做風險排序，不能換算成精確 mAP；驗證只用了 CCPD 的條件。_"]
    return gallery, "\n".join(md)


def build_ui():
    os.environ.setdefault("GRADIO_ANALYTICS_ENABLED", "False")   # 不對外回報使用統計
    import gradio as gr

    with gr.Blocks(title="邊緣車牌偵測：場域風險預檢 demo") as demo:
        gr.Markdown("# 邊緣車牌偵測 · 場域風險預檢\n"
                    "上傳**同一個場域**的多張影像（不需要標註）：左邊看偵測框，右邊看這批影像的風險等級與依據。"
                    "模型為 YOLO11n（CCPD-Base 訓練），CPU 推論。")
        with gr.Row():
            files = gr.File(file_count="multiple", file_types=["image"], label="影像（jpg / png）")
            conf = gr.Slider(0.05, 0.9, value=0.25, step=0.05, label="畫框的信心門檻（不影響風險計算）")
        btn = gr.Button("偵測 + 預檢", variant="primary")
        with gr.Row():
            gallery = gr.Gallery(label="偵測結果", columns=3, height=520)
            report = gr.Markdown()
        btn.click(run, inputs=[files, conf], outputs=[gallery, report])
    return demo


if __name__ == "__main__":
    build_ui().launch(server_name=os.environ.get("HOST", "127.0.0.1"), server_port=int(os.environ.get("PORT", 7860)))
