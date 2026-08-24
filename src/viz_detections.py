"""把 Kaggle 上跑出來的偵測結果圖（已畫框）組成一張對照網格。

輸入是一批 `{split}_{i}.jpg` 檔案（ultralytics `Results.plot()` 存出來的圖，
框跟信心分數已經畫在圖上，這裡不重新推論、不重新畫框），純粹排版組圖。

可選加上車牌文字辨識（OCR）標註：用第三方預訓練套件 `hyperlpr3`，**不是本專案
訓練的模型**。本專案的偵測（YOLO）跟這個 OCR 是兩個完全獨立的東西，OCR 只用
於視覺化參考，圖上與程式裡都會清楚標明來源，不能混淆成「模型辨識結果」。

用法：
    python -m src.viz_detections --src detections/ --eval-json results/baseline_eval.json \
        --exp baseline --out results/figs/baseline_detections_grid.png
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

ORDER = ["test_base", "test_db", "test_fn", "test_rotate",
         "test_tilt", "test_weather", "test_blur", "test_challenge"]

LABELS = {
    "test_base": "Base", "test_db": "DB", "test_fn": "FN",
    "test_rotate": "Rotate", "test_tilt": "Tilt", "test_weather": "Weather",
    "test_blur": "Blur", "test_challenge": "Challenge",
}


def load_map50(eval_json: Path | None) -> dict[str, float]:
    if not eval_json or not eval_json.exists():
        return {}
    d = json.loads(eval_json.read_text(encoding="utf-8"))
    return {r["split"]: r["map50"] for r in d["rows"]}


def build_ocr_catcher():
    """回傳 hyperlpr3 的辨識器；套件沒裝就回傳 None（OCR 是可選功能）。"""
    try:
        import hyperlpr3 as lpr3
    except ImportError:
        print("[viz] 未安裝 hyperlpr3，略過車牌文字辨識（純視覺化用的第三方套件，非必要依賴）")
        return None
    return lpr3.LicensePlateCatcher()


def recognize_plate(catcher, img_path: Path) -> str | None:
    """對圖片跑第三方 OCR，回傳信心最高的車牌文字；沒偵測到回傳 None。"""
    import cv2

    im = cv2.imread(str(img_path))
    if im is None:
        return None
    results = catcher(im)
    if not results:
        return None
    results = sorted(results, key=lambda r: r[1], reverse=True)
    return results[0][0]


def main() -> None:
    ap = argparse.ArgumentParser(description="組偵測結果對照網格")
    ap.add_argument("--src", required=True, help="含 {split}_{i}.jpg 的資料夾")
    ap.add_argument("--eval-json", default=None, help="results/<exp>_eval.json，用來標註 mAP")
    ap.add_argument("--exp", default="baseline")
    ap.add_argument("--out", default="results/figs/detections_grid.png")
    ap.add_argument("--per-split", type=int, default=2, help="每子集顯示幾張")
    ap.add_argument("--ocr", action="store_true", default=True,
                     help="疊加第三方 OCR（hyperlpr3）辨識出的車牌文字，僅供視覺化參考")
    ap.add_argument("--no-ocr", dest="ocr", action="store_false")
    args = ap.parse_args()

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from PIL import Image

    plt.rcParams["font.sans-serif"] = ["Heiti TC", "Songti TC", "Arial Unicode MS", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False

    src = Path(args.src)
    map50 = load_map50(Path(args.eval_json) if args.eval_json else None)

    pat = re.compile(r"^(test_[a-z]+)_(\d+)\.jpg$")
    by_split: dict[str, list[Path]] = {s: [] for s in ORDER}
    for p in sorted(src.glob("*.jpg")):
        m = pat.match(p.name)
        if m and m.group(1) in by_split:
            by_split[m.group(1)].append(p)

    splits = [s for s in ORDER if by_split[s]]
    if not splits:
        raise SystemExit(f"在 {src} 底下找不到符合 test_<split>_<i>.jpg 命名的檔案")

    catcher = build_ocr_catcher() if args.ocr else None

    ncols = args.per_split
    nrows = len(splits)
    row_height = 3.4 if catcher is None else 3.7
    fig, axes = plt.subplots(nrows, ncols, figsize=(ncols * 3.2, nrows * row_height))
    if nrows == 1:
        axes = [axes]

    for row, split in enumerate(splits):
        imgs = by_split[split][:ncols]
        row_axes = axes[row] if ncols > 1 else [axes[row]]
        for col in range(ncols):
            ax = row_axes[col]
            ax.axis("off")
            if col < len(imgs):
                ax.imshow(Image.open(imgs[col]))
                if catcher is not None:
                    text = recognize_plate(catcher, imgs[col])
                    caption = f"OCR(第三方模型): {text}" if text else "OCR(第三方模型): 未辨識出"
                    ax.text(0.5, -0.04, caption, transform=ax.transAxes,
                             ha="center", va="top", fontsize=9.5, color="#8A4B00")
            if col == 0:
                label = LABELS.get(split, split)
                mp = map50.get(split)
                title = f"{label}  mAP@0.5={mp:.3f}" if mp is not None else label
                ax.set_title(title, loc="left", fontsize=13, fontweight="bold", x=-0.05)

    title_lines = [
        f"偵測結果對照 — {args.exp}",
        "（框與信心分數由 ultralytics 直接畫出，未經人工修改）",
    ]
    if catcher is not None:
        title_lines.append("（橘字車牌文字來自第三方預訓練 OCR〔hyperlpr3〕，非本專案訓練，僅供參考）")
    fig.suptitle("\n".join(title_lines), fontsize=10.5, x=0.5, ha="center")
    fig.tight_layout(rect=(0.02, 0, 0.98, 0.93))

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=130)
    plt.close(fig)
    print(f"[viz] 完成：{out_path}")


if __name__ == "__main__":
    main()
