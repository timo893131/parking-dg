"""跨擾動評估，產出表②。

對已訓練好的權重，在 val 集上套用 5 維 × 3 強度（共 15 種）的測試端擾動
（src/perturb.py，第三方 albumentations，不是本專案的 DDA），量測掉分幅度。
重用 src/eval.py 的 eval_split()，確保跟表① 用的是同一套評估邏輯，不會因為
兩邊實作不同而讓數字不可比。

用法（在 Kaggle，已有 baseline 權重與 workspace/ds 之後）：
    python -m src.eval_degradation --weights runs/baseline/weights/best.pt --ds /kaggle/working/ds

本機重畫表格/圖（不重新推論）：
    python -m src.eval_degradation --from-json results/baseline_degradation.json
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from src.eval import eval_split
from src.perturb import DIMENSIONS, LEVELS, apply_split, materialize_identity
from src.utils import CJK_FONTS, REPO_ROOT, env_info, pick_device

DIM_LABELS = {
    "fog": "霧", "rain": "雨", "lowlight": "低光",
    "motion_blur": "運動模糊", "sensor_noise": "感測器雜訊",
}

# 跟表① 的石板藍/灰/橘同一套視覺語言延伸出來的 5 色，刻意避開 matplotlib 預設 tab10。
LINE_COLORS = {
    "fog": "#4C6C8C", "rain": "#2E8B7A", "lowlight": "#6B4C8C",
    "motion_blur": "#D9622B", "sensor_noise": "#B0343C",
}


def render_table(rows: list[dict], exp: str, src_json: Path, env: dict, base_map50: float | None,
                  n_images: int | None = None, l0_row: dict | None = None) -> str:
    by_dim: dict[str, dict[str, dict]] = {d: {} for d in DIMENSIONS}
    for r in rows:
        by_dim[r["dim"]][r["level"]] = r

    out = ["# 表② 跨擾動退化曲線", "",
           f"實驗：`{exp}`　權重同表①的 baseline，未重新訓練。測試端擾動為第三方 "
           f"`albumentations`（見 `src/perturb.py`），與訓練完全無關。", ""]
    if n_images:
        out += [f"每個 (維度, 強度) 組合評估 val 集前 {n_images} 張（固定子集，非全部 2000 張——"
                f"這是輔助性的擾動曲線，用小樣本把 15 種組合的總執行時間控制住）。", ""]

    if l0_row:
        out += [f"**L0 無擾動參考**（在同一批 val 前 {n_images} 張上實測）："
                f"mAP@0.5:0.95 = **{l0_row['map50_95']:.4f}**、mAP@0.5 = {l0_row['map50']:.4f}", ""]
    elif base_map50 is not None:
        out += [f"**L0 無擾動參考：未測。** 這份結果檔是舊版程式產生的，L0 的 mAP@0.5 = {base_map50:.4f} "
                f"是借用表① `test_base` 的整體數字（不是同一批圖片，見 `reports/audit_2026-08-25.md` 第 5 項），"
                f"mAP@0.5:0.95 的 L0 沒有量。`notebooks/colab_runner.ipynb` 的表② cell 會重跑並實測 L0。", ""]

    for key, title in (("map50_95", "mAP@0.5:0.95（主要指標）"), ("map50", "mAP@0.5（次要指標）")):
        ref = l0_row[key] if l0_row else None
        out += [f"## {title}", "", "| 擾動維度 | L0 | L1 | L2 | L3 | L3 相對 L0 |", "|---|---:|---:|---:|---:|---:|"]
        for d in DIMENSIONS:
            cells = []
            for lv in LEVELS:
                r = by_dim[d].get(lv)
                cells.append(f"{r[key]:.4f}" if r else "未測")
            l3 = by_dim[d].get("L3")
            rel = f"{(l3[key] - ref) / ref * 100:+.1f}%" if (ref and l3) else "—"
            out.append(f"| {DIM_LABELS.get(d, d)}（{d}） | {f'{ref:.4f}' if ref else '未測'} | "
                       f"{cells[0]} | {cells[1]} | {cells[2]} | {rel} |")
        out.append("")

    out += ["---", "",
            f"**來源**：`{src_json.name}`　**commit**：`{env.get('git_hash', 'unknown')}`　"
            f"**ultralytics**：{env.get('ultralytics', 'n/a')}　**GPU**：{env.get('gpu', 'n/a')}", "",
            "數字來自 `src/eval.py` 的 `eval_split()`，與表①同一套評估邏輯。",
            "擾動只作用在測試時的 val 集圖片上，訓練權重完全未變動、未重訓。"]
    return "\n".join(out) + "\n"


def render_figure(rows: list[dict], exp: str, src_json: Path, env: dict,
                   base_map50: float | None, out_path: Path, l0_row: dict | None = None) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from src.utils import setup_plot_fonts

    setup_plot_fonts()

    by_dim: dict[str, dict[str, dict]] = {d: {} for d in DIMENSIONS}
    for r in rows:
        by_dim[r["dim"]][r["level"]] = r

    x_labels = (["L0\n(無擾動)"] if l0_row else []) + LEVELS
    x = list(range(len(x_labels)))

    fig, axes = plt.subplots(1, 2, figsize=(13, 5.5), sharey=True)
    for ax, (key, title) in zip(axes, (("map50_95", "mAP@0.5:0.95（主要）"), ("map50", "mAP@0.5（次要）"))):
        for d in DIMENSIONS:
            ys = ([l0_row[key]] if l0_row else []) + [by_dim[d].get(lv, {}).get(key) for lv in LEVELS]
            ax.plot(x, ys, marker="o", linewidth=2.2, color=LINE_COLORS.get(d), label=DIM_LABELS.get(d, d))
        ax.set_xticks(x)
        ax.set_xticklabels(x_labels, fontsize=12)
        ax.set_title(title, fontsize=13)
        ax.set_ylim(0, 1.05)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
    axes[0].set_ylabel("mAP", fontsize=13)
    axes[0].legend(fontsize=11, loc="lower left")
    fig.suptitle(f"表② 跨擾動退化曲線 — {exp}", fontsize=14)
    note = "" if l0_row else "　（L0 未實測：舊版結果檔，待 Colab 重跑）"
    fig.text(0.01, 0.01, f"來源: {src_json.name}  commit: {env.get('git_hash', 'unknown')}{note}",
              fontsize=9, color="#26313C")
    fig.tight_layout(rect=(0, 0.03, 1, 0.94))

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def regenerate_from_json(json_path: Path) -> None:
    d = json.loads(json_path.read_text(encoding="utf-8"))
    exp, env, rows = d["exp"], d["env"], d["rows"]
    base_map50 = d.get("base_map50")
    n_images = d.get("n_images")

    rep_name = "smoke_table2.md" if exp.startswith("smoke") else "table2_degradation.md"
    rep = REPO_ROOT / "reports" / rep_name
    l0_row = d.get("l0_row")
    rep.write_text(render_table(rows, exp, json_path, env, base_map50, n_images, l0_row), encoding="utf-8")

    fig_p = REPO_ROOT / "results" / "figs" / f"{exp}_table2_degradation.png"
    render_figure(rows, exp, json_path, env, base_map50, fig_p, l0_row)

    print(f"[eval_degradation] 已從 {json_path} 重新產生：\n  {rep}\n  {fig_p}")


def main() -> None:
    ap = argparse.ArgumentParser(description="跨擾動評估（表②）")
    ap.add_argument("--weights", required=False)
    ap.add_argument("--ds", default="workspace/ds")
    ap.add_argument("--val-split", default="val")
    ap.add_argument("--exp", default=None)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--device", default=None)
    ap.add_argument("--out", default="results")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--n-images", type=int, default=300,
                     help="每個 (維度,強度) 組合取 val 集前幾張（固定子集，可重現）。"
                          "表② 是輔助性擾動曲線，不需要跟表① 一樣用滿 2000 張")
    ap.add_argument("--ref-map50", type=float, default=None,
                     help="選用：表①的 test_base mAP@0.5，僅印出來對照/查核，"
                          "不用於本表——本表的 L0 一律在 val 前 n_images 張上實測")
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

    src_images = ds_root / "images" / args.val_split
    src_labels = ds_root / "labels" / args.val_split
    if not src_images.is_dir():
        raise SystemExit(f"{src_images} 不存在，請確認 --ds / --val-split")

    from ultralytics import YOLO

    model = YOLO(args.weights)
    tmp = REPO_ROOT / "runs" / exp / "_eval_yaml"

    l0_name = materialize_identity(src_images, src_labels, ds_root, n_images=args.n_images)
    l0_row = eval_split(model, ds_root, l0_name, tmp, args.imgsz, device)
    base_map50 = l0_row["map50"]
    print(f"  {'(L0 無擾動)':14s}       mAP50={base_map50:.4f}  mAP50-95={l0_row['map50_95']:.4f}")
    if args.ref_map50 is not None:
        print(f"  [對照] 表①的 test_base mAP50={args.ref_map50:.4f}（僅供查核，不用於本表）")

    rows = []
    for dim in DIMENSIONS:
        for level in LEVELS:
            split_name = apply_split(src_images, src_labels, dim, level, ds_root,
                                      seed=args.seed, n_images=args.n_images)
            row = eval_split(model, ds_root, split_name, tmp, args.imgsz, device)
            row["dim"] = dim
            row["level"] = level
            rows.append(row)
            print(f"  {dim:14s} {level}  mAP50={row['map50']:.4f}  mAP50-95={row['map50_95']:.4f}")

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    env = env_info()

    json_p = out_dir / f"{exp}_degradation.json"
    json_p.write_text(
        json.dumps({"exp": exp, "weights": args.weights, "env": env,
                    "base_map50": base_map50, "l0_row": l0_row, "ref_map50": args.ref_map50,
                    "n_images": args.n_images, "rows": rows},
                   indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    rep_name = "smoke_table2.md" if exp.startswith("smoke") else "table2_degradation.md"
    rep = REPO_ROOT / "reports" / rep_name
    rep.write_text(render_table(rows, exp, json_p, env, base_map50, args.n_images, l0_row), encoding="utf-8")

    fig_p = REPO_ROOT / "results" / "figs" / f"{exp}_table2_degradation.png"
    render_figure(rows, exp, json_p, env, base_map50, fig_p, l0_row)

    print(f"\n[eval_degradation] 完成。\n  {json_p}\n  {rep}\n  {fig_p}")


if __name__ == "__main__":
    main()
