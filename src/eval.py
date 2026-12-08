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

from src.utils import CJK_FONTS, REPO_ROOT, env_info, pick_device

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


def eval_split(model, ds_root: Path, split: str, tmp_dir: Path, imgsz: int, device: str,
               validator=None) -> dict:
    """validator：None = ultralytics 預設；表③ 的 CLAHE 模型傳 src.augment.make_validator(True)。"""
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
    r = model.val(data=str(y), imgsz=imgsz, device=device, split="val", validator=validator,
                  verbose=False, plots=False, save_json=False, project=str(tmp_dir / "_val"), name="v",
                  exist_ok=True)
    b = r.box
    return {
        "split": split,
        "map50": round(float(b.map50), 5),
        "map50_95": round(float(b.map), 5),
        "precision": round(float(b.mp), 5),
        "recall": round(float(b.mr), 5),
    }


PALETTE = {
    "bar": "#4C6C8C",       # 單色系主色：石板藍
    "base": "#9AA5B1",      # Base 參考值：中性灰，跟其他子集區隔開
    "accent": "#D9622B",    # 強調色：標出落差最大的子集
    "text": "#26313C",
}


def render_figure(rows: list[dict], exp: str, src_json: Path, env: dict, out_path: Path) -> None:
    """畫 table1 長條圖：主要指標 mAP@0.5:0.95（實心長條），mAP@0.5 以空心橫線標在同一根柱上，
    標出落差最大的子集。mAP@0.5 在 CCPD 已接近飽和（Base 0.995），看不出差異，所以不當主指標。"""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams["font.size"] = 12
    plt.rcParams["font.sans-serif"] = CJK_FONTS
    plt.rcParams["axes.unicode_minus"] = False

    ordered = [r for s in ORDER for r in rows if r["split"] == s]
    labels = [LABELS.get(r["split"], r["split"]).split("（")[0] for r in ordered]
    values = [r["map50_95"] for r in ordered]
    values50 = [r["map50"] for r in ordered]

    non_base = [(i, r) for i, r in enumerate(ordered) if r["split"] != "test_base"]
    worst_idx = min(non_base, key=lambda t: t[1]["map50_95"])[0] if non_base else None

    colors = []
    for i, r in enumerate(ordered):
        if r["split"] == "test_base":
            colors.append(PALETTE["base"])
        elif i == worst_idx:
            colors.append(PALETTE["accent"])
        else:
            colors.append(PALETTE["bar"])

    fig, ax = plt.subplots(figsize=(10, 5.5))
    bars = ax.bar(labels, values, color=colors, width=0.6)

    for bar, v in zip(bars, values):
        ax.text(bar.get_x() + bar.get_width() / 2, v + 0.01, f"{v:.3f}",
                 ha="center", va="bottom", fontsize=12, color=PALETTE["text"])
    for bar, v in zip(bars, values50):
        x0, w = bar.get_x(), bar.get_width()
        ax.plot([x0, x0 + w], [v, v], color=PALETTE["text"], linewidth=1.4, linestyle="--")
    ax.plot([], [], color=PALETTE["text"], linestyle="--", label="mAP@0.5（次要，已飽和）")
    ax.legend(loc="upper right", fontsize=10, frameon=False)

    ax.set_ylim(0, 1.16)
    ax.set_ylabel("mAP@0.5:0.95（主要指標）", fontsize=13)
    ax.set_title(f"表① 場域落差 — {exp}（YOLO11n, CCPD-Base 訓練）", fontsize=14, pad=14)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.tick_params(axis="x", labelsize=12, rotation=20)
    ax.tick_params(axis="y", labelsize=12)

    fig.text(0.01, 0.01,
              f"來源: {src_json.name}  commit: {env.get('git_hash', 'unknown')}  "
              f"灰=Base 參考　橘=mAP@0.5:0.95 落差最大子集",
              fontsize=9, color=PALETTE["text"])

    fig.tight_layout(rect=(0, 0.03, 1, 1))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def render_table(rows: list[dict], exp: str, src_json: Path, env: dict) -> str:
    base = next((r for r in rows if r["split"] == "test_base"), None)

    def gap(r, key):
        if not base or base[key] <= 0 or r["split"] == "test_base":
            return "—"
        return f"{(r[key] - base[key]) / base[key] * 100:+.1f}%"

    out = [
        "# 表① 場域落差",
        "",
        f"實驗：`{exp}`　權重訓練於 CCPD-Base，測試於各子集（每子集 2000 張）。",
        "",
        "**主要指標是 mAP@0.5:0.95**：mAP@0.5 在 CCPD 上已接近飽和（Base 0.995，其他子集 0.95–0.995），"
        "看不出場域差異；mAP@0.5:0.95 要求框更準，才拉得開。mAP@0.5 保留為次要指標。",
        "",
        "| 子集 | **mAP@0.5:0.95** | 相對 Base | mAP@0.5 | 相對 Base | Precision | Recall |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for r in rows:
        out.append(
            f"| {LABELS.get(r['split'], r['split'])} | **{r['map50_95']:.4f}** | {gap(r, 'map50_95')} | "
            f"{r['map50']:.4f} | {gap(r, 'map50')} | {r['precision']:.4f} | {r['recall']:.4f} |"
        )
    out += [
        "",
        "> 子集之間有部分重疊（CCPD 官方子集非互斥，例如同一張圖可能同時屬於 Blur 與 DB），"
        "各列不是獨立樣本；train/val 與所有測試子集則零重疊。見 `reports/audit_2026-08-25.md` 第 1 項。",
        "",
        "---",
        "",
        f"**來源**：`{src_json}`　**commit**：`{env.get('git_hash', 'unknown')}`　"
        f"**ultralytics**：{env.get('ultralytics', 'n/a')}　**GPU**：{env.get('gpu', 'n/a')}",
        "",
        "所有數字由 `src/eval.py` 直接從 ultralytics 回傳值寫入，未經任何人工調整。",
    ]
    return "\n".join(out) + "\n"


def regenerate_from_json(json_path: Path) -> None:
    """不重新跑推論，只從既有的 <exp>_eval.json 重畫表格與圖。
    用途：本機沒有 GPU/資料集，但想重畫圖表樣式時使用。數字仍完全來自該 json。
    """
    d = json.loads(json_path.read_text(encoding="utf-8"))
    exp, env, rows = d["exp"], d["env"], d["rows"]

    rep_name = "smoke_table1.md" if exp.startswith("smoke") else "table1_domain_gap.md"
    rep = REPO_ROOT / "reports" / rep_name
    rep.parent.mkdir(parents=True, exist_ok=True)
    rep.write_text(render_table(rows, exp, json_path, env), encoding="utf-8")

    fig_p = REPO_ROOT / "results" / "figs" / f"{exp}_table1_domain_gap.png"
    render_figure(rows, exp, json_path, env, fig_p)

    print(f"[eval] 已從 {json_path} 重新產生：\n  {rep}\n  {fig_p}")


def main() -> None:
    ap = argparse.ArgumentParser(description="跨子集評估")
    ap.add_argument("--weights", required=False)
    ap.add_argument("--ds", default="workspace/ds")
    ap.add_argument("--exp", default=None, help="實驗名稱，預設由權重路徑推斷")
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--device", default=None)
    ap.add_argument("--out", default="results")
    ap.add_argument("--from-json", default=None,
                     help="不重新推論，直接從既有 <exp>_eval.json 重畫表格與圖")
    ap.add_argument("--no-report", action="store_true",
                     help="只寫 results/<exp>_eval.json/.csv，不覆寫 reports/ 與圖（用於平台重現性檢查等輔助評估）")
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

    if args.no_report:
        print(f"\n[eval] 完成（--no-report）。\n  {json_p}")
        return

    # exp 名稱以 smoke 開頭時寫到獨立檔案，不覆蓋正式的 table1_domain_gap.md
    # （make smoke 常態性執行，曾經真的把 baseline 的表①覆蓋成 smoke 假資料，見 2026-08-25 修正）
    rep_name = "smoke_table1.md" if exp.startswith("smoke") else "table1_domain_gap.md"
    rep = REPO_ROOT / "reports" / rep_name
    rep.parent.mkdir(parents=True, exist_ok=True)
    rep.write_text(render_table(rows, exp, json_p, env), encoding="utf-8")

    fig_p = REPO_ROOT / "results" / "figs" / f"{exp}_table1_domain_gap.png"
    render_figure(rows, exp, json_p, env, fig_p)

    print(f"\n[eval] 完成。\n  {json_p}\n  {rep}\n  {fig_p}")


if __name__ == "__main__":
    main()
