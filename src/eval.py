"""跨子集評估，產出表① 場域落差。

對 workspace/ds 底下所有 test_* split 各跑一次 val，收集 mAP 等指標，
輸出 results/<exp>_eval.json / .csv 與 reports/table1_domain_gap.md。

規則：所有數字直接來自 ultralytics 的回傳值，不做任何手動填寫或估算。
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import yaml

from src.utils import REPO_ROOT, env_info, pick_device

# 表格呈現順序。test_base 排第一，因為其他子集都要跟它比。
ORDER = ["test_base", "test_db", "test_fn", "test_rotate",
         "test_tilt", "test_weather", "test_blur", "test_challenge"]

LABELS = {
    "test_base": "Base（標準條件）",
    "test_db": "DB（過亮／過暗）",
    "test_fn": "FN（過遠／過近）",
    "test_rotate": "Rotate（水平旋轉）",
    "test_tilt": "Tilt（傾斜視角）",
    "test_weather": "Weather（雨雪霧）",
    "test_blur": "Blur（模糊）",
    "test_challenge": "Challenge（綜合困難）",
}


def discover_splits(ds_root: Path) -> list[str]:
    d = ds_root / "images"
    found = sorted(p.name for p in d.iterdir() if p.is_dir() and p.name.startswith("test_"))
    return [s for s in ORDER if s in found] + [s for s in found if s not in ORDER]


def eval_split(model, ds_root: Path, split: str, tmp_dir: Path, imgsz: int, device: str) -> dict:
    y = tmp_dir / f"data_{split}.yaml"
    y.parent.mkdir(parents=True, exist_ok=True)
    y.write_text(
        yaml.safe_dump({
            "path": str(ds_root.resolve()),
            "train": f"images/{split}",   # ultralytics 要求存在，評估時不會用到
            "val": f"images/{split}",
            "names": {0: "plate"},
        }, sort_keys=False),
        encoding="utf-8",
    )
    r = model.val(data=str(y), imgsz=imgsz, device=device, split="val",
                  verbose=False, plots=False, save_json=False)
    b = r.box
    return {
        "split": split,
        "map50": round(float(b.map50), 5),
        "map50_95": round(float(b.map), 5),
        "precision": round(float(b.mp), 5),
        "recall": round(float(b.mr), 5),
    }


def render_table(rows: list[dict], exp: str, src_json: Path, env: dict) -> str:
    base = next((r for r in rows if r["split"] == "test_base"), None)
    out = [
        "# 表① 場域落差",
        "",
        f"實驗：`{exp}`　權重訓練於 CCPD-Base，測試於各子集。",
        "",
        "| 子集 | mAP@0.5 | mAP@0.5:0.95 | Precision | Recall | 相對 Base 落差 |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for r in rows:
        if base and base["map50"] > 0:
            delta = (r["map50"] - base["map50"]) / base["map50"] * 100
            gap = "—" if r["split"] == "test_base" else f"{delta:+.1f}%"
        else:
            gap = "—"
        out.append(
            f"| {LABELS.get(r['split'], r['split'])} | {r['map50']:.4f} | "
            f"{r['map50_95']:.4f} | {r['precision']:.4f} | {r['recall']:.4f} | {gap} |"
        )
    out += [
        "",
        "---",
        "",
        f"**來源**：`{src_json}`　**commit**：`{env.get('git_hash', 'unknown')}`　"
        f"**ultralytics**：{env.get('ultralytics', 'n/a')}",
        "",
        "所有數字由 `src/eval.py` 直接從 ultralytics 回傳值寫入，未經任何人工調整。",
    ]
    return "\n".join(out) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser(description="跨子集評估")
    ap.add_argument("--weights", required=True)
    ap.add_argument("--ds", default="workspace/ds")
    ap.add_argument("--exp", default=None, help="實驗名稱，預設由權重路徑推斷")
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--device", default=None)
    ap.add_argument("--out", default="results")
    args = ap.parse_args()

    ds_root = Path(args.ds)
    exp = args.exp or Path(args.weights).parent.parent.name
    device = pick_device(args.device)
    splits = discover_splits(ds_root)
    if not splits:
        raise SystemExit(f"{ds_root}/images 底下找不到任何 test_* split")
    print(f"[eval] exp={exp} device={device} splits={splits}")

    from ultralytics import YOLO

    model = YOLO(args.weights)
    tmp = REPO_ROOT / "runs" / exp / "_eval_yaml"
    rows = []
    for s in splits:
        row = eval_split(model, ds_root, s, tmp, args.imgsz, device)
        rows.append(row)
        print(f"  {s:18s} mAP50={row['map50']:.4f}  mAP50-95={row['map50_95']:.4f}")

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    env = env_info()

    json_p = out_dir / f"{exp}_eval.json"
    json_p.write_text(
        json.dumps({"exp": exp, "weights": args.weights, "env": env, "rows": rows},
                   indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    with open(out_dir / f"{exp}_eval.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    rep = REPO_ROOT / "reports" / "table1_domain_gap.md"
    rep.parent.mkdir(parents=True, exist_ok=True)
    rep.write_text(render_table(rows, exp, json_p, env), encoding="utf-8")

    print(f"\n[eval] 完成。\n  {json_p}\n  {rep}")


if __name__ == "__main__":
    main()
