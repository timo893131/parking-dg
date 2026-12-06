"""失敗案例分析：從退化最多的真實子集挑錯誤樣本，分類錯誤原因並畫成圖片網格。

分類規則（事先定好，CCPD 每張圖恰好一個車牌）：
- 漏檢 miss   ：沒有任何預測框跟 GT 的 IoU ≥ 0.1
- 框不準 loc  ：最佳 IoU 落在 [0.1, 0.75)。mAP@0.5:0.95 從 IoU 0.5 一路算到 0.95，
               這類錯誤正是 mAP@0.5 看不到、mAP@0.5:0.95 會扣分的部分
- 正確 ok     ：最佳 IoU ≥ 0.75
- 誤檢 fp     ：跟 GT 的 IoU < 0.1 的額外預測框（另外計數，一張圖可能同時「正確」又「有誤檢」）
信心門檻 conf=0.25（ultralytics predict 預設值）。

這支程式**會讀標註**（要知道錯在哪），所以只用於分析，不屬於表⑤ 的無標註預檢。

用法（Colab）：
    python -m src.failure_analysis --model baseline=runs/baseline/weights/best.pt \
        --model physaug=<runs>/physaug/weights/best.pt --ds /content/ds
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from src.eval import LABELS
from src.utils import REPO_ROOT, env_info, pick_device

IOU_HIT, IOU_OK, CONF = 0.1, 0.75, 0.25
CATS = ["miss", "loc", "fp"]
CAT_LABELS = {"miss": "漏檢", "loc": "框不準（0.1 ≤ IoU < 0.75）", "fp": "誤檢", "ok": "正確"}


def iou(a: np.ndarray, b: np.ndarray) -> float:
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return float(inter / ua) if ua > 0 else 0.0


def read_gt(label_path: Path, w: int, h: int) -> np.ndarray:
    _, cx, cy, bw, bh = (float(v) for v in label_path.read_text().split()[:5])
    return np.array([(cx - bw / 2) * w, (cy - bh / 2) * h, (cx + bw / 2) * w, (cy + bh / 2) * h])


def classify(gt: np.ndarray, boxes: np.ndarray) -> dict:
    ious = [iou(gt, b) for b in boxes]
    best = max(ious) if ious else 0.0
    cat = "miss" if best < IOU_HIT else ("loc" if best < IOU_OK else "ok")
    return {"cat": cat, "best_iou": round(best, 4), "n_fp": int(sum(1 for v in ious if v < IOU_HIT))}


def predict_boxes(model, img: np.ndarray, imgsz: int, device: str, preprocess: str | None):
    """回傳原圖座標的 (boxes xyxy, confs)。CLAHE 模型先 letterbox+CLAHE（跟訓練一致），再把框映射回原圖。"""
    if preprocess != "clahe":
        r = model.predict(img, imgsz=imgsz, conf=CONF, device=device, verbose=False)[0]
        return r.boxes.xyxy.cpu().numpy(), r.boxes.conf.cpu().numpy()
    from src.augment import letterbox_clahe

    h, w = img.shape[:2]
    ratio = min(imgsz / h, imgsz / w, 1.0)
    dw, dh = (imgsz - round(w * ratio)) / 2, (imgsz - round(h * ratio)) / 2
    r = model.predict(letterbox_clahe(img, imgsz), imgsz=imgsz, conf=CONF, device=device, verbose=False)[0]
    b = r.boxes.xyxy.cpu().numpy().copy()
    b[:, [0, 2]] = (b[:, [0, 2]] - dw) / ratio
    b[:, [1, 3]] = (b[:, [1, 3]] - dh) / ratio
    return b, r.boxes.conf.cpu().numpy()


def analyze(model, ds_root: Path, split: str, imgsz: int, device: str, preprocess: str | None,
            limit: int | None) -> list[dict]:
    imgs = sorted((ds_root / "images" / split).glob("*.jpg"))[:limit]
    out = []
    for p in imgs:
        im = cv2.imread(str(p))
        h, w = im.shape[:2]
        gt = read_gt(ds_root / "labels" / split / f"{p.stem}.txt", w, h)
        boxes, confs = predict_boxes(model, im, imgsz, device, preprocess)
        rec = classify(gt, boxes)
        rec.update({"name": p.name, "gt": [round(float(v), 1) for v in gt],
                    "pred": [[round(float(v), 1) for v in b] + [round(float(c), 3)] for b, c in zip(boxes, confs)]})
        out.append(rec)
    return out


def pick_examples(recs: list[dict], cat: str, k: int) -> list[dict]:
    if cat == "fp":
        cand = sorted((r for r in recs if r["n_fp"] > 0), key=lambda r: -max(
            (p[4] for p in r["pred"] if iou(np.array(r["gt"]), np.array(p[:4])) < IOU_HIT), default=0))
    elif cat == "loc":
        cand = sorted((r for r in recs if r["cat"] == "loc"), key=lambda r: r["best_iou"])
    else:
        cand = sorted((r for r in recs if r["cat"] == "miss"), key=lambda r: r["name"])
    return cand[:k]


def crop_with_boxes(img: np.ndarray, rec: dict, size: int = 260) -> np.ndarray:
    gt = np.array(rec["gt"])
    preds = [np.array(p[:4]) for p in rec["pred"]]
    boxes = [gt] + preds
    x1 = min(b[0] for b in boxes); y1 = min(b[1] for b in boxes)
    x2 = max(b[2] for b in boxes); y2 = max(b[3] for b in boxes)
    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
    half = max(x2 - x1, y2 - y1, 120) * 0.75
    h, w = img.shape[:2]
    X1, Y1 = int(max(0, cx - half)), int(max(0, cy - half))
    X2, Y2 = int(min(w, cx + half)), int(min(h, cy + half))
    vis = img.copy()
    cv2.rectangle(vis, tuple(map(int, gt[:2])), tuple(map(int, gt[2:])), (60, 200, 60), 2)
    for p in rec["pred"]:
        cv2.rectangle(vis, (int(p[0]), int(p[1])), (int(p[2]), int(p[3])), (40, 90, 230), 2)
        cv2.putText(vis, f"{p[4]:.2f}", (int(p[0]), max(12, int(p[1]) - 4)), cv2.FONT_HERSHEY_SIMPLEX,
                    0.5, (40, 90, 230), 1, cv2.LINE_AA)
    crop = vis[Y1:Y2, X1:X2]
    return cv2.resize(crop, (size, size)) if crop.size else np.zeros((size, size, 3), np.uint8)


def render_grid(per_split: dict[str, list[dict]], ds_root: Path, exp: str, out_path: Path, k: int = 5) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from src.utils import setup_plot_fonts

    setup_plot_fonts()
    rows = [(s, c) for s in per_split for c in CATS]
    fig, axes = plt.subplots(len(rows), k, figsize=(2.3 * k, 2.5 * len(rows)))
    axes = np.atleast_2d(axes)
    for i, (split, cat) in enumerate(rows):
        ex = pick_examples(per_split[split], cat, k)
        for j in range(k):
            ax = axes[i, j]
            ax.axis("off")
            if j < len(ex):
                img = cv2.imread(str(ds_root / "images" / split / ex[j]["name"]))
                ax.imshow(cv2.cvtColor(crop_with_boxes(img, ex[j]), cv2.COLOR_BGR2RGB))
                ax.set_title(f"IoU={ex[j]['best_iou']:.2f}", fontsize=9)
            elif j == 0:
                ax.text(0.5, 0.5, "（無此類樣本）", ha="center", va="center", fontsize=10)
        axes[i, 0].text(-0.08, 0.5, f"{LABELS.get(split, split).split('（')[0]}\n{CAT_LABELS[cat].split('（')[0]}",
                        transform=axes[i, 0].transAxes, ha="right", va="center", fontsize=11)
    fig.suptitle(f"失敗案例 — {exp}（綠=標註 GT，藍=預測框+信心；conf≥{CONF}）", fontsize=13)
    fig.tight_layout(rect=(0.06, 0, 1, 0.97))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=130)
    plt.close(fig)


def summarize(recs: list[dict]) -> dict:
    n = len(recs)
    c = {k: sum(1 for r in recs if r["cat"] == k) for k in ("ok", "loc", "miss")}
    return {"n": n, **c, "imgs_with_fp": sum(1 for r in recs if r["n_fp"] > 0),
            "n_fp_boxes": sum(r["n_fp"] for r in recs),
            "mean_best_iou_detected": round(float(np.mean([r["best_iou"] for r in recs if r["cat"] != "miss"]))
                                            if any(r["cat"] != "miss" for r in recs) else 0.0, 4)}


def render_report(all_results: dict, out_md: Path) -> None:
    lines = ["# 失敗案例分析", "",
             f"分類規則：漏檢 = 沒有預測框與 GT 的 IoU ≥ {IOU_HIT}；框不準 = 最佳 IoU ∈ [{IOU_HIT}, {IOU_OK})；"
             f"正確 = 最佳 IoU ≥ {IOU_OK}；誤檢 = 與 GT IoU < {IOU_HIT} 的額外框。conf ≥ {CONF}。", "",
             "子集依表① baseline mAP@0.5:0.95 掉最多的三個挑選（DB、FN、Blur）。", "",
             "| 模型 | 子集 | 張數 | 正確 | 框不準 | 漏檢 | 有誤檢的張數 | 誤檢框數 | 已偵測者平均最佳 IoU |",
             "|---|---|---:|---:|---:|---:|---:|---:|---:|"]
    for exp, d in all_results.items():
        for split, s in d["summary"].items():
            lines.append(f"| {exp} | {LABELS.get(split, split)} | {s['n']} | {s['ok']} | {s['loc']} | {s['miss']} | "
                         f"{s['imgs_with_fp']} | {s['n_fp_boxes']} | {s['mean_best_iou_detected']:.4f} |")
    lines += ["", "圖：" + "、".join(f"`results/figs/failure_{e}.png`" for e in all_results), "",
              "---", "", "**來源**：" + "、".join(f"`results/failure/{e}.json`（commit `{d['env'].get('git_hash')}`）"
                                                for e, d in all_results.items()),
              "", "數字由 `src/failure_analysis.py` 直接計算，未經人工調整。"]
    out_md.write_text("\n".join(lines) + "\n", encoding="utf-8")


def worst_splits(eval_json: Path, k: int = 3) -> list[str]:
    rows = json.loads(eval_json.read_text(encoding="utf-8"))["rows"]
    rows = [r for r in rows if r["split"] != "test_base"]
    return [r["split"] for r in sorted(rows, key=lambda r: r["map50_95"])[:k]]


def main() -> None:
    ap = argparse.ArgumentParser(description="失敗案例分析")
    ap.add_argument("--model", action="append", required=True,
                    help="exp=path/to/best.pt[:clahe]，可重複")
    ap.add_argument("--ds", default="workspace/ds")
    ap.add_argument("--splits", nargs="*", default=None, help="預設：表① baseline mAP@0.5:0.95 最低的 3 個子集")
    ap.add_argument("--eval-json", default=str(REPO_ROOT / "results" / "baseline_eval.json"))
    ap.add_argument("--limit", type=int, default=None, help="每子集最多幾張（預設全部）")
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--device", default=None)
    ap.add_argument("--out", default=str(REPO_ROOT / "results"))
    ap.add_argument("--report", default=str(REPO_ROOT / "reports" / "failure_analysis.md"))
    args = ap.parse_args()

    from ultralytics import YOLO

    ds_root, out = Path(args.ds), Path(args.out)
    splits = args.splits or worst_splits(Path(args.eval_json))
    device = pick_device(args.device)
    all_results = {}
    for spec in args.model:
        exp, rest = spec.split("=", 1)
        weights, _, pre = rest.partition(":")
        model = YOLO(weights)
        per_split = {s: analyze(model, ds_root, s, args.imgsz, device, pre or None, args.limit) for s in splits}
        res = {"exp": exp, "weights": weights, "preprocess": pre or None, "env": env_info(),
               "rules": {"iou_hit": IOU_HIT, "iou_ok": IOU_OK, "conf": CONF},
               "summary": {s: summarize(r) for s, r in per_split.items()}, "per_image": per_split}
        (out / "failure").mkdir(parents=True, exist_ok=True)
        (out / "failure" / f"{exp}.json").write_text(json.dumps(res, indent=1, ensure_ascii=False), encoding="utf-8")
        render_grid(per_split, ds_root, exp, out / "figs" / f"failure_{exp}.png")
        all_results[exp] = res
        print(f"[failure] {exp}: " + "; ".join(f"{s} {v}" for s, v in res["summary"].items()))
    render_report(all_results, Path(args.report))
    print(f"[failure] 寫入 {args.report}")


if __name__ == "__main__":
    main()
