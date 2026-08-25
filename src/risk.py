"""場域風險預檢，產出表⑤（本專案差異化核心）。

目標：不看標註，只看模型對一批新場域圖片的偵測輸出本身，能不能預先判斷
「這個場域大概會不會出問題」。對 8 個 CCPD 子集各算一組無標註代理指標，
再跟表①已經算出的真實 mAP@0.5 做 Spearman 相關，驗證代理指標有沒有用。

硬性要求：predict_split() 只讀 images/，完全不碰 labels/。

用法（在 Kaggle，已有 baseline 權重、workspace/ds、results/baseline_eval.json 之後）：
    python -m src.risk --weights runs/baseline/weights/best.pt --ds /kaggle/working/ds

本機重畫表格/圖（不重新推論）：
    python -m src.risk --from-json results/site_risk.json
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from src.eval import LABELS, ORDER, discover_splits
from src.utils import REPO_ROOT, env_info, pick_device

PALETTE = {
    "point": "#4C6C8C",
    "base": "#9AA5B1",
    "accent": "#D9622B",
    "text": "#26313C",
}


def predict_split(model, ds_root: Path, split: str, imgsz: int, device: str) -> dict:
    """對一個子集跑純推論，只讀圖片，完全不碰 labels/。

    conf_mean：每張圖裡「信心最高的偵測框」的平均信心。
    conf_entropy：每張圖最高信心的二元熵 -p*log2(p)-(1-p)*log2(1-p) 的平均，
        p 接近 0 或 1（很確定有/沒有）熵低，p 接近 0.5（模稜兩可）熵高。
    """
    img_dir = ds_root / "images" / split
    results = model.predict(source=str(img_dir), imgsz=imgsz, conf=0.001, device=device,
                             verbose=False, stream=True)

    n_images = 0
    n_detections = 0
    max_confs = []
    for r in results:
        n_images += 1
        confs = r.boxes.conf
        n_detections += len(confs)
        max_confs.append(float(confs.max()) if len(confs) > 0 else 0.0)

    arr = np.asarray(max_confs, dtype=np.float64)
    eps = 1e-9
    p = np.clip(arr, eps, 1 - eps)
    entropy = -(p * np.log2(p) + (1 - p) * np.log2(1 - p))

    return {
        "split": split,
        "n_images": n_images,
        "n_detections": n_detections,
        "n_images_no_detection": int((arr == 0.0).sum()),
        "conf_mean": round(float(arr.mean()), 5),
        "conf_entropy": round(float(entropy.mean()), 5),
    }


def merge_with_map(rows: list[dict], eval_json_path: Path) -> list[dict]:
    eval_rows = {r["split"]: r["map50"] for r in json.loads(eval_json_path.read_text(encoding="utf-8"))["rows"]}
    merged = []
    for r in rows:
        m = dict(r)
        m["map50"] = eval_rows.get(r["split"])
        merged.append(m)
    return merged


def compute_correlations(rows: list[dict]) -> dict:
    from scipy.stats import spearmanr

    maps = np.array([r["map50"] for r in rows], dtype=np.float64)
    out = {}
    for metric in ("conf_mean", "conf_entropy"):
        vals = np.array([r[metric] for r in rows], dtype=np.float64)
        rho, p = spearmanr(vals, maps)
        out[metric] = {"rho": round(float(rho), 4), "p_value": round(float(p), 4)}
    return out


def render_table(rows: list[dict], corr: dict, exp: str, src_json: Path, env: dict) -> str:
    ordered = [r for s in ORDER for r in rows if r["split"] == s]
    out = [
        "# 表⑤ 場域風險預檢（無標註代理指標）",
        "",
        f"實驗：`{exp}`　權重同表①的 baseline。指標計算**完全不讀標註**，"
        f"只看模型對該子集圖片的偵測輸出本身。",
        "",
        "| 子集 | 張數 | 偵測框數 | 無偵測張數 | conf_mean | conf_entropy | 實際 mAP@0.5 |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for r in ordered:
        out.append(
            f"| {LABELS.get(r['split'], r['split'])} | {r['n_images']} | {r['n_detections']} | "
            f"{r['n_images_no_detection']} | {r['conf_mean']:.4f} | {r['conf_entropy']:.4f} | "
            f"{r['map50']:.4f} |"
        )

    out += [
        "",
        "## 與實際 mAP 的相關性（Spearman）",
        "",
        "| 代理指標 | ρ | p-value | 方向是否符合直覺 |",
        "|---|---:|---:|---|",
    ]
    for metric, label, expect in (
        ("conf_mean", "conf_mean", "正相關（信心越高，mAP 應該越高）"),
        ("conf_entropy", "conf_entropy", "負相關（越不確定，mAP 應該越低）"),
    ):
        c = corr[metric]
        rho = c["rho"]
        ok = (rho > 0) if metric == "conf_mean" else (rho < 0)
        out.append(f"| {label} | {rho:+.4f} | {c['p_value']:.4f} | {'✅ 符合' if ok else '⚠️ 不符合'}（{expect}） |")

    out += [
        "",
        "> **n=8，樣本數等於子集數，統計檢定力很弱，這張表僅供「派工優先序排序」參考，"
        "不足以下強結論。** 用途是：不用花人力標註新場域，先用 conf_mean/conf_entropy "
        "掃一輪，分數低的場域優先派工現場校正。",
        "",
        "---",
        "",
        f"**來源**：`{src_json.name}`　**commit**：`{env.get('git_hash', 'unknown')}`　"
        f"**ultralytics**：{env.get('ultralytics', 'n/a')}",
        "",
        "conf_mean / conf_entropy 由 `src/risk.py` 的 `predict_split()` 直接從 ultralytics "
        "的推論結果計算，未讀取任何 labels/ 標註檔；mAP@0.5 取自表①的 `baseline_eval.json`，"
        "未經任何人工調整。",
    ]
    return "\n".join(out) + "\n"


def render_figure(rows: list[dict], corr: dict, exp: str, src_json: Path, env: dict, out_path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams["font.size"] = 12
    plt.rcParams["font.sans-serif"] = ["Heiti TC", "Songti TC", "Arial Unicode MS", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False

    ordered = [r for s in ORDER for r in rows if r["split"] == s]
    short_labels = [LABELS.get(r["split"], r["split"]).split("（")[0] for r in ordered]

    fig, axes = plt.subplots(1, 2, figsize=(12, 5.5))
    metrics = [("conf_mean", "conf_mean（信心均值）"), ("conf_entropy", "conf_entropy（信心熵）")]

    for ax, (metric, title) in zip(axes, metrics):
        xs = [r[metric] for r in ordered]
        ys = [r["map50"] for r in ordered]
        colors = [PALETTE["base"] if r["split"] == "test_base" else PALETTE["point"] for r in ordered]
        ax.scatter(xs, ys, c=colors, s=90, edgecolors=PALETTE["text"], linewidths=0.6, zorder=3)
        for x, y, lab in zip(xs, ys, short_labels):
            ax.annotate(lab, (x, y), textcoords="offset points", xytext=(6, 4), fontsize=10,
                        color=PALETTE["text"])
        c = corr[metric]
        ax.set_title(f"{title}\nρ={c['rho']:+.3f}, p={c['p_value']:.3f}", fontsize=12.5)
        ax.set_xlabel(metric, fontsize=12)
        ax.set_ylabel("實際 mAP@0.5", fontsize=12)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    fig.suptitle(f"表⑤ 場域風險預檢 — {exp}（無標註代理指標 vs 實際 mAP，n=8）", fontsize=14)
    fig.text(0.01, 0.01, f"來源: {src_json.name}  commit: {env.get('git_hash', 'unknown')}",
              fontsize=9, color=PALETTE["text"])
    fig.tight_layout(rect=(0, 0.03, 1, 0.92))

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def regenerate_from_json(json_path: Path) -> None:
    d = json.loads(json_path.read_text(encoding="utf-8"))
    exp, env, rows, corr = d["exp"], d["env"], d["rows"], d["corr"]

    smoke = exp.startswith("smoke")
    rep = REPO_ROOT / "reports" / ("smoke_table5.md" if smoke else "table5_site_risk.md")
    rep.write_text(render_table(rows, corr, exp, json_path, env), encoding="utf-8")

    fig_p = REPO_ROOT / "results" / "figs" / ("smoke_site_risk_scatter.png" if smoke else "site_risk_scatter.png")
    render_figure(rows, corr, exp, json_path, env, fig_p)

    print(f"[risk] 已從 {json_path} 重新產生：\n  {rep}\n  {fig_p}")


def main() -> None:
    ap = argparse.ArgumentParser(description="場域風險預檢（表⑤）")
    ap.add_argument("--weights", required=False)
    ap.add_argument("--ds", default="workspace/ds")
    ap.add_argument("--eval-json", default="results/baseline_eval.json",
                     help="表①的評估結果，用來取得各子集實際 mAP@0.5 做相關性驗證")
    ap.add_argument("--exp", default=None)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--device", default=None)
    ap.add_argument("--out", default="results")
    ap.add_argument("--from-json", default=None)
    args = ap.parse_args()

    if args.from_json:
        regenerate_from_json(Path(args.from_json))
        return
    if not args.weights:
        raise SystemExit("--weights 為必填（除非用 --from-json）")

    ds_root = Path(args.ds)
    exp = args.exp or Path(args.weights).parent.parent.name
    device = pick_device(args.device)
    splits = discover_splits(ds_root)
    if not splits:
        raise SystemExit(f"{ds_root}/images 底下找不到任何 test_* split")
    print(f"[risk] exp={exp} device={device} splits={splits}")

    from ultralytics import YOLO

    model = YOLO(args.weights)
    rows = []
    for s in splits:
        row = predict_split(model, ds_root, s, args.imgsz, device)
        rows.append(row)
        print(f"  {s:18s} conf_mean={row['conf_mean']:.4f}  conf_entropy={row['conf_entropy']:.4f}  "
              f"n_images={row['n_images']}")

    eval_json_path = Path(args.eval_json)
    rows = merge_with_map(rows, eval_json_path)
    corr = compute_correlations(rows)
    print(f"[risk] Spearman: conf_mean rho={corr['conf_mean']['rho']:+.4f} "
          f"p={corr['conf_mean']['p_value']:.4f} | "
          f"conf_entropy rho={corr['conf_entropy']['rho']:+.4f} p={corr['conf_entropy']['p_value']:.4f}")

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    env = env_info()

    smoke = exp.startswith("smoke")
    json_p = out_dir / ("smoke_site_risk.json" if smoke else "site_risk.json")
    json_p.write_text(
        json.dumps({"exp": exp, "weights": args.weights, "eval_json": str(eval_json_path),
                    "env": env, "rows": rows, "corr": corr},
                   indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    rep = REPO_ROOT / "reports" / ("smoke_table5.md" if smoke else "table5_site_risk.md")
    rep.write_text(render_table(rows, corr, exp, json_p, env), encoding="utf-8")

    fig_p = REPO_ROOT / "results" / "figs" / ("smoke_site_risk_scatter.png" if smoke else "site_risk_scatter.png")
    render_figure(rows, corr, exp, json_p, env, fig_p)

    print(f"\n[risk] 完成。\n  {json_p}\n  {rep}\n  {fig_p}")


if __name__ == "__main__":
    main()
