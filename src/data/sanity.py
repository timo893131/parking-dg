"""資料集健檢：跨 split 洩漏、框數統計、越界框、標註格式。

最重要的一項是「跨 split 重複檔名數必須為 0」。
train/val 與任何 test_* 有重疊，整個表① 就沒有意義。
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path


def check(ds_root: Path) -> tuple[str, bool]:
    manifest_p = ds_root / "manifest.json"
    if not manifest_p.exists():
        raise SystemExit(f"找不到 {manifest_p}，請先跑 ccpd_to_yolo.py")
    manifest = json.loads(manifest_p.read_text(encoding="utf-8"))

    lines = ["# 資料集健檢報告", "", f"資料集：`{ds_root}`　seed：{manifest['seed']}", ""]
    ok = True

    # --- 1. 各 split 統計 ---
    lines += ["## 1. 各 split 統計", "",
              "| split | 影像數 | 框數 | 跳過 | 越界(已 clip) | 平均框面積比 |",
              "|---|---:|---:|---:|---:|---:|"]
    for s in manifest["stats"]:
        lines.append(
            f"| {s['split']} | {s['n_images']} | {s['n_boxes']} | "
            f"{s['n_skipped']} | {s['n_clipped']} | {s['mean_area_ratio']:.5f} |"
        )
        if s["n_images"] == 0:
            ok = False
            lines.append(f"| ❌ {s['split']} 沒有任何影像 | | | | | |")
    lines.append("")

    # --- 2. 跨 split 洩漏（最關鍵） ---
    # 硬性：train / val 與任何其他 split 必須零重疊（模型看過的圖不能出現在評估裡）。
    # 軟性：test_* 彼此重疊不是洩漏——CCPD 官方子集（db/fn/blur/...）本來就不是互斥分類，
    # 同一張圖可能同時被標成「模糊」與「過暗」。只標 ⚠️ 並列出數字，見 reports/audit_2026-08-25.md 第 1 項。
    lines += ["## 2. 跨 split 洩漏檢查", ""]
    assigned = {k: set(v) for k, v in manifest["assigned"].items()}
    names = sorted(assigned)
    hard, soft = [], []
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            inter = assigned[a] & assigned[b]
            if not inter:
                continue
            is_hard = {a, b} & {"train", "val"} or "test_base" in (a, b)
            (hard if is_hard else soft).append((a, b, len(inter)))

    if hard:
        ok = False
        lines += ["| split A | split B | 重複數 |", "|---|---|---:|"]
        lines += [f"| {a} | {b} | **{n}** |" for a, b, n in hard]
        lines += ["", "❌ **train/val/test_base 與其他 split 有重疊，這是真正的洩漏，表① 在修好之前不具意義。**"]
    else:
        lines.append("✅ train / val / test_base 與所有其他 split 兩兩互斥，重複檔名數為 0。")
    lines.append("")
    if soft:
        n_files = len(set().union(*[assigned[a] & assigned[b] for a, b, _ in soft]))
        lines += ["⚠️ 以下 test_* 子集彼此有重疊（共 "
                  f"{sum(n for *_, n in soft)} 筆配對實例、{n_files} 個不重複檔案）。"
                  "這不是洩漏：CCPD 官方子集本來就非互斥。影響是各子集不是獨立樣本，"
                  "子集之間的比較要打折扣。", "",
                  "| split A | split B | 重複數 |", "|---|---|---:|"]
        lines += [f"| {a} | {b} | {n} |" for a, b, n in soft]
        lines.append("")

    # --- 3. 標註檔格式抽查 ---
    lines += ["## 3. 標註格式抽查（每個 split 抽 50 筆）", "",
              "| split | 檢查數 | 格式錯誤 | 數值越界 |", "|---|---:|---:|---:|"]
    for split in names:
        lbl_dir = ds_root / "labels" / split
        if not lbl_dir.is_dir():
            continue
        files = sorted(lbl_dir.glob("*.txt"))[:50]
        bad_fmt = bad_range = 0
        for f in files:
            for line in f.read_text(encoding="utf-8").strip().splitlines():
                parts = line.split()
                if len(parts) != 5:
                    bad_fmt += 1
                    continue
                try:
                    vals = [float(v) for v in parts[1:]]
                except ValueError:
                    bad_fmt += 1
                    continue
                if any(v < 0 or v > 1 for v in vals):
                    bad_range += 1
        if bad_fmt or bad_range:
            ok = False
        lines.append(f"| {split} | {len(files)} | {bad_fmt} | {bad_range} |")
    lines.append("")

    lines.append("## 結論")
    lines.append("✅ **通過，可以開始訓練。**" if ok else "❌ **未通過，先修好上面的問題。**")
    return "\n".join(lines) + "\n", ok


def main() -> None:
    ap = argparse.ArgumentParser(description="資料集健檢")
    ap.add_argument("--ds", default="workspace/ds")
    ap.add_argument("--out", default="reports/data_sanity.md")
    args = ap.parse_args()

    report, ok = check(Path(args.ds))
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(report, encoding="utf-8")
    print(report)
    print(f"報告寫入 {out}")
    raise SystemExit(0 if ok else 1)


if __name__ == "__main__":
    main()
