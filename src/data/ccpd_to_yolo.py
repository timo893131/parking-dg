"""CCPD -> YOLO 資料集轉換。

CCPD 的標註全部編碼在檔名裡，以 '-' 分隔七個欄位：
    025-95_113-154&383_386&473-386&473_177&454_154&383_363&402-0_0_22_27_27_33_16-37-15.jpg
    [0] 面積比  [1] 傾斜度(水平_垂直)  [2] 邊界框 x1&y1_x2&y2
    [3] 四頂點  [4] 車牌號索引  [5] 亮度  [6] 模糊度

輸出採用「symlink 影像 + 實體 label」的結構，因為 Kaggle 的 /kaggle/input
是唯讀且資料量龐大，不能複製。ultralytics 靠路徑中的 /images/ -> /labels/
置換來找標註，所以目錄名稱必須是 images / labels。

    {out}/images/{split}/xxx.jpg   -> symlink
    {out}/labels/{split}/xxx.txt   -> 實體檔
    {out}/manifest.json
"""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

from PIL import Image

# CCPD 的子集目錄名 -> 本專案的 split 名。ccpd_np 沒有車牌、檔名格式不同，排除。
SUBSET_DIRS = {
    "ccpd_base": "base",
    "ccpd_db": "db",
    "ccpd_fn": "fn",
    "ccpd_rotate": "rotate",
    "ccpd_tilt": "tilt",
    "ccpd_weather": "weather",
    "ccpd_blur": "blur",
    "ccpd_challenge": "challenge",
}


class ParseError(ValueError):
    pass


def parse_ccpd_name(name: str) -> tuple[int, int, int, int]:
    """從 CCPD 檔名解出邊界框 (x1, y1, x2, y2)，單位為像素。"""
    stem = Path(name).stem
    fields = stem.split("-")
    if len(fields) < 3:
        raise ParseError(f"欄位數不足: {name}")
    try:
        p1, p2 = fields[2].split("_")
        x1, y1 = (int(v) for v in p1.split("&"))
        x2, y2 = (int(v) for v in p2.split("&"))
    except Exception as e:  # noqa: BLE001
        raise ParseError(f"邊界框解析失敗: {name} ({e})") from e

    if x2 <= x1 or y2 <= y1:
        raise ParseError(f"邊界框不合法: {name}")
    return x1, y1, x2, y2


def to_yolo_line(box: tuple[int, int, int, int], w: int, h: int) -> tuple[str, bool]:
    """轉成 YOLO 格式字串。第二個回傳值表示是否曾越界（需要 clip）。"""
    x1, y1, x2, y2 = box
    clipped = x1 < 0 or y1 < 0 or x2 > w or y2 > h
    x1, y1 = max(0, x1), max(0, y1)
    x2, y2 = min(w, x2), min(h, y2)
    cx = (x1 + x2) / 2 / w
    cy = (y1 + y2) / 2 / h
    bw = (x2 - x1) / w
    bh = (y2 - y1) / h
    return f"0 {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}", clipped


def find_subset_dirs(root: Path) -> dict[str, Path]:
    """在 data_root 底下（含一層子目錄）尋找 ccpd_* 目錄。"""
    found: dict[str, Path] = {}
    candidates = [root, *[p for p in root.iterdir() if p.is_dir()]] if root.is_dir() else []
    for cand in candidates:
        for dname, split in SUBSET_DIRS.items():
            d = cand / dname
            if d.is_dir() and split not in found:
                found[split] = d
    return found


def build_split(
    images: list[Path],
    split: str,
    out_root: Path,
) -> dict:
    """為一組影像建立 symlink 與 label，回傳統計資訊。"""
    img_dir = out_root / "images" / split
    lbl_dir = out_root / "labels" / split
    img_dir.mkdir(parents=True, exist_ok=True)
    lbl_dir.mkdir(parents=True, exist_ok=True)

    n_ok = n_skip = n_clip = 0
    area_ratios: list[float] = []

    for src in images:
        try:
            box = parse_ccpd_name(src.name)
            with Image.open(src) as im:  # 只讀 header，不解碼整張圖
                w, h = im.size
            line, clipped = to_yolo_line(box, w, h)
        except (ParseError, OSError):
            n_skip += 1
            continue

        link = img_dir / src.name
        if not link.exists():
            try:
                link.symlink_to(src.resolve())
            except OSError:
                n_skip += 1
                continue
        (lbl_dir / f"{src.stem}.txt").write_text(line + "\n", encoding="utf-8")

        parts = line.split()
        area_ratios.append(float(parts[3]) * float(parts[4]))
        n_clip += int(clipped)
        n_ok += 1

    return {
        "split": split,
        "n_images": n_ok,
        "n_boxes": n_ok,  # CCPD 每張圖恰好一個車牌
        "n_skipped": n_skip,
        "n_clipped": n_clip,
        "mean_area_ratio": round(sum(area_ratios) / len(area_ratios), 6) if area_ratios else 0.0,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="CCPD -> YOLO 轉換")
    ap.add_argument("--data-root", required=True, help="CCPD 解壓後的根目錄")
    ap.add_argument("--out", default="workspace/ds", help="輸出資料集目錄")
    ap.add_argument("--n-train", type=int, default=20000)
    ap.add_argument("--n-val", type=int, default=2000)
    ap.add_argument("--n-test", type=int, default=2000, help="每個測試子集的抽樣張數")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    rng = random.Random(args.seed)
    root = Path(args.data_root)
    out_root = Path(args.out)

    subsets = find_subset_dirs(root)
    if "base" not in subsets:
        raise SystemExit(f"在 {root} 底下找不到 ccpd_base，請確認 --data-root")
    print(f"找到 {len(subsets)} 個子集: {sorted(subsets)}")

    stats: list[dict] = []
    assigned: dict[str, list[str]] = {}

    # base 切成 train / val / test_base，三者互斥
    base_imgs = sorted(subsets["base"].glob("*.jpg"))
    rng.shuffle(base_imgs)
    need = args.n_train + args.n_val + args.n_test
    if len(base_imgs) < need:
        raise SystemExit(f"ccpd_base 只有 {len(base_imgs)} 張，不足 {need} 張")

    cuts = {
        "train": base_imgs[: args.n_train],
        "val": base_imgs[args.n_train : args.n_train + args.n_val],
        "test_base": base_imgs[args.n_train + args.n_val : need],
    }
    for split, imgs in cuts.items():
        stats.append(build_split(imgs, split, out_root))
        assigned[split] = [p.name for p in imgs]
        print(f"  {split}: {len(imgs)}")

    # 其餘子集各抽 n_test 張
    for split, d in sorted(subsets.items()):
        if split == "base":
            continue
        imgs = sorted(d.glob("*.jpg"))
        rng.shuffle(imgs)
        imgs = imgs[: args.n_test]
        name = f"test_{split}"
        stats.append(build_split(imgs, name, out_root))
        assigned[name] = [p.name for p in imgs]
        print(f"  {name}: {len(imgs)}")

    manifest = {
        "seed": args.seed,
        "data_root": str(root),
        "out": str(out_root),
        "n_train": args.n_train,
        "n_val": args.n_val,
        "n_test": args.n_test,
        "stats": stats,
        "assigned": assigned,
    }
    out_root.mkdir(parents=True, exist_ok=True)
    (out_root / "manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(f"\n完成。manifest 寫入 {out_root / 'manifest.json'}")


if __name__ == "__main__":
    main()
