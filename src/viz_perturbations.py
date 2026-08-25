"""把套用擾動後的偵測結果圖（已畫框）組成一張「原圖 -> L1 -> L2 -> L3」對照網格。

輸入命名慣例：`orig.jpg`、`{dim}_{level}.jpg`（例如 `fog_L1.jpg`），
都是 ultralytics `Results.plot()` 存出來的圖（框與信心分數已畫在圖上）。

用法：
    python -m src.viz_perturbations --src pert_detections/ \
        --dims fog lowlight motion_blur \
        --out results/figs/baseline_perturbation_grid.png
"""
from __future__ import annotations

import argparse
from pathlib import Path

LEVELS = ["L1", "L2", "L3"]

DIM_LABELS = {
    "fog": "霧", "rain": "雨", "lowlight": "低光",
    "motion_blur": "運動模糊", "sensor_noise": "感測器雜訊",
}


def main() -> None:
    ap = argparse.ArgumentParser(description="組擾動偵測結果對照網格")
    ap.add_argument("--src", required=True, help="含 orig.jpg 與 {dim}_{level}.jpg 的資料夾")
    ap.add_argument("--dims", nargs="+", default=["fog", "lowlight", "motion_blur"])
    ap.add_argument("--out", default="results/figs/detections_perturbation_grid.png")
    args = ap.parse_args()

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from PIL import Image

    plt.rcParams["font.sans-serif"] = ["Heiti TC", "Songti TC", "Arial Unicode MS", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False

    src = Path(args.src)
    orig_path = src / "orig.jpg"
    if not orig_path.exists():
        raise SystemExit(f"找不到 {orig_path}")

    ncols = 1 + len(LEVELS)
    nrows = len(args.dims)
    fig, axes = plt.subplots(nrows, ncols, figsize=(ncols * 3.0, nrows * 3.6))
    if nrows == 1:
        axes = [axes]

    for row, dim in enumerate(args.dims):
        row_axes = axes[row]
        ax0 = row_axes[0]
        ax0.axis("off")
        ax0.imshow(Image.open(orig_path))
        ax0.set_title(f"{DIM_LABELS.get(dim, dim)}\n原圖（無擾動）", loc="left", fontsize=12, fontweight="bold")

        for col, level in enumerate(LEVELS, start=1):
            ax = row_axes[col]
            ax.axis("off")
            p = src / f"{dim}_{level}.jpg"
            if p.exists():
                ax.imshow(Image.open(p))
                ax.set_title(level, fontsize=12)
            else:
                ax.text(0.5, 0.5, f"缺 {p.name}", ha="center", va="center", transform=ax.transAxes)

    fig.suptitle("表② 擾動視覺化 — baseline\n（框與信心分數由 ultralytics 直接畫出，未經人工修改）",
                 fontsize=11, x=0.5, ha="center")
    fig.tight_layout(rect=(0.02, 0, 0.98, 0.93))

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=130)
    plt.close(fig)
    print(f"[viz] 完成：{out_path}")


if __name__ == "__main__":
    main()
