"""表③ 強健性訓練：各設定 vs baseline，在表①所有真實子集 + 表②擾動上的比較。

兩個子命令：

    # 1) 評估一個模型（Colab GPU）。真實子集 = 表①的 8 個 test_*；擾動 = 表② 的 val 前 300 張 × (L0 + 5 維 × 3 強度)
    python -m src.eval_table3 run --exp physaug --weights <runs>/physaug/weights/best.pt --ds /content/ds

    # 2) 彙整成報告（任何地方，不需 GPU；只讀 results/table3/*.json）
    python -m src.eval_table3 render

設計決定（事先寫死，不看結果再調）：
- 主要指標 mAP@0.5:0.95，次要 mAP@0.5
- 「改善 / 變差」門檻 |Δ| ≥ 0.01（mAP 絕對值）。小於門檻一律標「≈」，不解讀
- 「最佳設定」的選法：7 個非 Base 真實子集的 mAP@0.5:0.95 平均 Δ 最大者。**只用真實子集選，
  合成擾動不參與選擇**（避免挑到只是剛好擅長 albumentations 擾動的設定）
- baseline 也用這支程式在同一個環境重新評估，表③ 內的數字彼此可比，不混用舊 json
"""
from __future__ import annotations

import argparse
import csv
import json
import re
from pathlib import Path

from src.eval import LABELS, ORDER, discover_splits, eval_split
from src.perturb import DIMENSIONS, LEVELS, apply_split, materialize_identity
from src.utils import REPO_ROOT, env_info, pick_device

OUT_DIR = REPO_ROOT / "results" / "table3"
THRESH = 0.01
DISPLAY_ORDER = ["baseline", "baseline_testclahe", "physaug", "physaug_strong", "clahe"]
EXP_LABELS = {
    "baseline": "baseline",
    "baseline_testclahe": "baseline + 測試端 CLAHE（不重訓）",
    "physaug": "A. 物理增強 v1",
    "physaug_strong": "B. 物理增強 strong",
    "clahe": "C. CLAHE 前處理（訓練+測試）",
}
PERT_SPLITS = ["pert_none_L0"] + [f"pert_{d}_{lv}" for d in DIMENSIONS for lv in LEVELS]


def exp_label(exp: str) -> str:
    for base, lab in EXP_LABELS.items():
        if exp == base:
            return lab
        if exp.startswith(base + "_s") and exp[len(base) + 2:].isdigit():
            return f"{lab}（seed {exp[len(base) + 2:]}）"
    return exp


def ensure_pert_splits(ds_root: Path, val_split: str, n_images: int, seed: int) -> list[str]:
    """表② 的擾動 split 若不存在就照同一組參數（seed、前 n 張）重建，保證跟表② 是同一批影像。"""
    src_img, src_lbl = ds_root / "images" / val_split, ds_root / "labels" / val_split
    names = []
    if not (ds_root / "images" / "pert_none_L0").is_dir():
        materialize_identity(src_img, src_lbl, ds_root, n_images=n_images)
    names.append("pert_none_L0")
    for d in DIMENSIONS:
        for lv in LEVELS:
            name = f"pert_{d}_{lv}"
            if not (ds_root / "images" / name).is_dir():
                apply_split(src_img, src_lbl, d, lv, ds_root, seed=seed, n_images=n_images)
            names.append(name)
    return names


def train_meta(weights: Path) -> dict:
    run_dir = weights.parent.parent
    meta = {}
    if (run_dir / "meta.json").exists():
        meta = json.loads((run_dir / "meta.json").read_text(encoding="utf-8"))
    rc = run_dir / "results.csv"
    if rc.exists():
        with open(rc, encoding="utf-8") as f:
            meta["epochs_completed"] = sum(1 for _ in csv.DictReader(f))
    return meta


def cmd_run(args) -> None:
    ds_root = Path(args.ds)
    weights = Path(args.weights)
    out = Path(args.out) / f"{args.exp}.json"
    if out.exists() and not args.force:
        print(f"[table3] {out} 已存在，跳過（--force 重跑）")
        return

    meta = train_meta(weights)
    preprocess = args.preprocess or (meta.get("config") or {}).get("preprocess")
    device = pick_device(args.device)

    from ultralytics import YOLO

    from src.augment import make_validator

    validator = make_validator(preprocess == "clahe")
    model = YOLO(str(weights))
    tmp = REPO_ROOT / "runs" / f"_table3_{args.exp}"

    splits = discover_splits(ds_root)
    if not args.skip_pert:
        splits += ensure_pert_splits(ds_root, args.val_split, args.n_pert, args.seed)
    print(f"[table3] exp={args.exp} preprocess={preprocess} device={device} n_splits={len(splits)}")

    rows = []
    for s in splits:
        r = eval_split(model, ds_root, s, tmp, args.imgsz, device, validator=validator)
        r["kind"] = "pert" if s.startswith("pert_") else "real"
        rows.append(r)
        print(f"  {s:24s} mAP50-95={r['map50_95']:.4f}  mAP50={r['map50']:.4f}")

    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({
        "exp": args.exp, "weights": str(weights), "preprocess": preprocess,
        "n_pert_images": None if args.skip_pert else args.n_pert,
        "train_meta": meta, "env": env_info(), "rows": rows,
    }, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[table3] 寫入 {out}")


# --------------------------------------------------------------------------- #
# render
# --------------------------------------------------------------------------- #
def load_all(res_dir: Path) -> dict[str, dict]:
    data = {}
    for p in sorted(res_dir.glob("*.json")):
        if p.name == "summary.json":
            continue
        d = json.loads(p.read_text(encoding="utf-8"))
        d["_path"] = p
        data[d["exp"]] = d
    order = [e for e in DISPLAY_ORDER if e in data]
    order += sorted(e for e in data if e not in order)
    return {e: data[e] for e in order}


def mark(delta: float) -> str:
    if delta >= THRESH:
        return "▲"
    if delta <= -THRESH:
        return "▼"
    return "≈"


def summarize(data: dict[str, dict]) -> dict:
    base = {r["split"]: r for r in data["baseline"]["rows"]}
    real = [s for s in ORDER if s in base and s != "test_base"]
    summary = {"threshold": THRESH, "real_splits_used_for_selection": real, "models": {}}
    for exp, d in data.items():
        if exp == "baseline":
            continue
        rows = {r["split"]: r for r in d["rows"]}
        deltas = [rows[s]["map50_95"] - base[s]["map50_95"] for s in real if s in rows]
        all_d = {s: rows[s]["map50_95"] - base[s]["map50_95"] for s in rows if s in base}
        summary["models"][exp] = {
            "mean_delta_map50_95_real_nonbase": round(sum(deltas) / len(deltas), 5) if deltas else None,
            "n_up": sum(1 for v in all_d.values() if v >= THRESH),
            "n_down": sum(1 for v in all_d.values() if v <= -THRESH),
            "n_compared": len(all_d),
        }
    trained = {e: m for e, m in summary["models"].items()
               if e != "baseline_testclahe" and m["mean_delta_map50_95_real_nonbase"] is not None
               and not re.search(r"_s\d+$", e)}
    summary["best_exp"] = (max(trained, key=lambda e: trained[e]["mean_delta_map50_95_real_nonbase"])
                           if trained else None)
    return summary


def _cell(v: float | None, ref: float | None) -> str:
    if v is None:
        return "未測"
    if ref is None:
        return f"{v:.4f}"
    dlt = v - ref
    return f"{v:.4f} ({dlt:+.3f} {mark(dlt)})"


def _table(data, splits, key, label_fn) -> list[str]:
    exps = list(data)
    base = {r["split"]: r for r in data["baseline"]["rows"]}
    out = ["| 子集 | " + " | ".join(exp_label(e) for e in exps) + " |",
           "|---|" + "---:|" * len(exps)]
    for s in splits:
        cells = []
        for e in exps:
            rows = {r["split"]: r for r in data[e]["rows"]}
            v = rows.get(s, {}).get(key)
            ref = None if e == "baseline" else base.get(s, {}).get(key)
            cells.append(_cell(v, ref))
        out.append(f"| {label_fn(s)} | " + " | ".join(cells) + " |")
    return out


def pert_label(s: str) -> str:
    if s == "pert_none_L0":
        return "L0 無擾動"
    _, dim_lv = s.split("_", 1)
    dim, lv = dim_lv.rsplit("_", 1)
    from src.eval_degradation import DIM_LABELS

    return f"{DIM_LABELS.get(dim, dim)} {lv}"


def render_spec(data) -> list[str]:
    out = ["| 設定 | physaug | preprocess | seed | epochs（設定/實際） | imgsz | batch | model | 訓練 commit |",
           "|---|---|---|---:|---|---:|---:|---|---|"]
    for e, d in data.items():
        m = d.get("train_meta") or {}
        c = m.get("config") or {}
        env = m.get("env") or {}
        if e == "baseline_testclahe":
            continue
        out.append(
            f"| {exp_label(e)} | {c.get('physaug', 'null（預設）')} | {c.get('preprocess', 'null（預設）')} | "
            f"{c.get('seed', '?')} | {c.get('epochs', '?')}/{m.get('epochs_completed', '?')} | {c.get('imgsz', '?')} | "
            f"{c.get('batch', '?')} | {c.get('model', '?')} | `{env.get('git_hash', '?')}` |")
    if any((d.get("train_meta") or {}).get("epochs_completed") is None for e, d in data.items() if e != "baseline_testclahe"):
        out += ["", "實際 epochs「?」：該次訓練沒有留下 results.csv／epochs 紀錄（baseline 是 2026-08 在 Kaggle 訓練，"
                "repo 只保留了 meta.json 與權重），無法從檔案證明跑滿。"]
    return out


def render_seed_check(data) -> list[str]:
    pairs = [(e, f"{e}_s1") for e in data if f"{e}_s1" in data]
    if not pairs:
        return ["**未測。** 沒有任何設定跑第二個 seed（notebook 的選用 cell）。"
                "在有第二個 seed 之前，表中 |Δ| 接近門檻 0.01 的差異都可能只是訓練隨機性。"]
    out = []
    for e0, e1 in pairs:
        r0 = {r["split"]: r for r in data[e0]["rows"]}
        r1 = {r["split"]: r for r in data[e1]["rows"]}
        out += [f"### {exp_label(e0)}：seed 0 vs seed 1（mAP@0.5:0.95）", "",
                "| 子集 | seed 0 | seed 1 | 差 |", "|---|---:|---:|---:|"]
        diffs = []
        for s in [x for x in ORDER if x in r0 and x in r1]:
            dd = r1[s]["map50_95"] - r0[s]["map50_95"]
            diffs.append(abs(dd))
            out.append(f"| {LABELS.get(s, s)} | {r0[s]['map50_95']:.4f} | {r1[s]['map50_95']:.4f} | {dd:+.4f} |")
        out += ["", f"真實子集上兩個 seed 的平均 |差| = {sum(diffs) / len(diffs):.4f}，最大 = {max(diffs):.4f}。"
                f"表中小於這個量級的 Δ 不應解讀為設定造成的差異。", ""]
    return out


def real_counts(data, e, real) -> tuple[int, int]:
    if e not in data or "baseline" not in data:
        return 0, 0
    b = {r["split"]: r["map50_95"] for r in data["baseline"]["rows"]}
    m = {r["split"]: r["map50_95"] for r in data[e]["rows"]}
    d = [m[s] - b[s] for s in real if s in m and s in b]
    return sum(x >= THRESH for x in d), sum(x <= -THRESH for x in d)


def render_selection(summary) -> list[str]:
    """事先定的規則選出平均 Δ 最高的訓練設定；跟第二名差多少、有沒有超過門檻，照實寫。"""
    best = summary.get("best_exp")
    if not best:
        return ["平均 Δ 最高的訓練設定：未測", ""]
    ms = {e: m["mean_delta_map50_95_real_nonbase"] for e, m in summary["models"].items()
          if e != "baseline_testclahe" and m["mean_delta_map50_95_real_nonbase"] is not None}
    out = [f"依事先定的規則（只看 7 個非 Base 真實子集的平均 Δ，只在需要重訓的設定中挑），"
           f"平均 Δ 最高的訓練設定：**{exp_label(best)}**（{ms[best]:+.4f}）。後續的失敗分析與表④ 用它。"]
    others = sorted(((v, e) for e, v in ms.items() if e != best), reverse=True)
    if others:
        v2, e2 = others[0]
        gap = ms[best] - v2
        out.append(f"它跟第二名 {exp_label(e2)}（{v2:+.4f}）差 {gap:.4f}"
                   + ("，**小於門檻 0.01**，加上只有一個 seed，兩者的排名不能當作證據；這裡的「最高」只是用來決定後續分析用哪顆模型。"
                      if gap < THRESH else "。"))
    neg = [exp_label(e) for e, v in ms.items() if v < 0]
    if neg:
        out.append("平均 Δ 為負（對真實子集整體沒有幫助）的設定：" + "、".join(neg) + "。")
    return out + [""]


def render_env_diff(data) -> list[str]:
    """baseline 與新設定的訓練環境差異（從 runs/*/meta.json），加上 Base 子集上各設定的 Δ。"""
    keys = ("python", "torch", "ultralytics", "albumentations", "opencv", "numpy", "gpu")
    envs = {e: (d.get("train_meta") or {}).get("env") or {} for e, d in data.items() if e != "baseline_testclahe"}
    if "baseline" not in envs:
        return []
    out = ["| 設定 | " + " | ".join(keys) + " |", "|---|" + "---|" * len(keys)]
    for e, env in envs.items():
        out.append(f"| {exp_label(e)} | " + " | ".join(str(env.get(k) or "未記錄") for k in keys) + " |")
    diff = [k for k in keys if len({str(env.get(k)) for env in envs.values()}) > 1]
    out.append("")
    if diff:
        out.append("不一致的項目：" + "、".join(diff) + "。沒有在新環境重訓 baseline 的對照組，所以無法把環境的影響跟設定的效果分開。")
    b = {r["split"]: r["map50_95"] for r in data["baseline"]["rows"]}
    base_d = []
    for e in envs:
        if e != "baseline":
            m = {r["split"]: r["map50_95"] for r in data[e]["rows"]}
            if "test_base" in m and "test_base" in b:
                base_d.append(f"{exp_label(e)} {m['test_base'] - b['test_base']:+.4f}")
    if base_d:
        out.append("參考：在沒有任何退化的 Base 子集上，各設定的 Δ 為 " + "、".join(base_d)
                   + "。若方向一致，可能是環境或訓練隨機性造成的整體偏移，解讀其他子集的小幅 Δ 時要一併考慮。")
    return out + [""]


def render_testtime_note(summary) -> list[str]:
    """規則只在「訓練設定」中挑；若不重訓的測試端 CLAHE 在同一個指標上更高，照實寫出來。"""
    ms = summary.get("models", {})
    best, tt = summary.get("best_exp"), ms.get("baseline_testclahe")
    if not (best and tt and ms.get(best)) or tt["mean_delta_map50_95_real_nonbase"] is None:
        return []
    b = ms[best]
    if tt["mean_delta_map50_95_real_nonbase"] <= b["mean_delta_map50_95_real_nonbase"]:
        return []
    return [f"**注意**：規則只在需要重訓的設定中挑選。不重訓、只在測試端加 CLAHE 的 baseline，真實子集平均 Δ "
            f"（{tt['mean_delta_map50_95_real_nonbase']:+.4f}）反而高於 {exp_label(best)}"
            f"（{b['mean_delta_map50_95_real_nonbase']:+.4f}）；但它在 {tt['n_compared']} 格中有 {tt['n_down']} 格 ▼"
            f"（{exp_label(best)} 只有 {b['n_down']} 格），主要掉在合成擾動。兩者都只有一個 seed。", ""]


def render_cross_table2(data) -> list[str]:
    """表③ 的擾動影像是在這次執行重新生成的；跟表② 的 baseline 數字比一次，差多少就寫多少。"""
    t2 = REPO_ROOT / "results" / "baseline_degradation.json"
    if "baseline" not in data or not t2.exists():
        return []
    d2 = json.loads(t2.read_text(encoding="utf-8"))
    ref = {r["split"]: r for r in d2["rows"]}
    if d2.get("l0_row"):
        ref["pert_none_L0"] = d2["l0_row"]
    diffs = []
    for r in data["baseline"]["rows"]:
        if r["split"] in ref:
            for k in ("map50_95", "map50"):
                diffs.append((abs(r[k] - ref[r["split"]][k]), k, r["split"], ref[r["split"]][k], r[k]))
    if not diffs:
        return []
    e3, e2 = data["baseline"].get("env") or {}, d2.get("env") or {}
    fmt = lambda e: "、".join(f"{k} {e.get(k) or '未記錄'}" for k in ("albumentations", "opencv", "numpy"))
    out = ["", "## 合成擾動的 baseline 數字為什麼跟表② 不同", "",
           f"表③ 的擾動影像是這次執行（commit `{e3.get('git_hash', '?')}`，{fmt(e3)}）用同一函式、同 seed 重新生成的；"
           f"表② 是另一次執行（commit `{e2.get('git_hash', '?')}`，{fmt(e2)}）。同一顆 baseline 在兩次生成的影像上："]
    for k, lab in (("map50_95", "mAP@0.5:0.95"), ("map50", "mAP@0.5")):
        dk = [x for x in diffs if x[1] == k]
        mx = max(dk)
        out.append(f"- {lab}：最大差 {mx[0]:.4f}（{pert_label(mx[2])}：表② {mx[3]:.4f} → 表③ {mx[4]:.4f}），"
                   f"中位數 {sorted(x[0] for x in dk)[len(dk) // 2]:.4f}")
    out += ["", "**表③ 內部的比較仍然有效**：五個模型是在同一次執行、同一批重新生成的影像上評估的。"
            "但**不要拿表③ 的數字去跟表② 的數字相減**；要講改善幅度，一律用表③ 自己的 baseline 欄。", ""]
    return out


def render_figure(data, summary, out_path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    from src.utils import setup_plot_fonts

    setup_plot_fonts()
    exps = [e for e in data if e != "baseline"]
    if not exps:
        return
    base = {r["split"]: r for r in data["baseline"]["rows"]}
    cols = [s for s in ORDER if s in base] + [f"pert_{d}_L3" for d in DIMENSIONS if f"pert_{d}_L3" in base]
    col_labels = [LABELS.get(s, s).split("（")[0] if s.startswith("test_") else pert_label(s) for s in cols]
    M = np.full((len(exps), len(cols)), np.nan)
    for i, e in enumerate(exps):
        rows = {r["split"]: r for r in data[e]["rows"]}
        for j, s in enumerate(cols):
            if s in rows:
                M[i, j] = rows[s]["map50_95"] - base[s]["map50_95"]
    lim = max(0.02, float(np.nanmax(np.abs(M)))) if np.isfinite(M).any() else 0.05
    fig, ax = plt.subplots(figsize=(1.0 * len(cols) + 3, 0.7 * len(exps) + 2.2))
    im = ax.imshow(M, cmap="RdBu", vmin=-lim, vmax=lim, aspect="auto")
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            if np.isfinite(M[i, j]):
                ax.text(j, i, f"{M[i, j]:+.3f}", ha="center", va="center", fontsize=10,
                        color="white" if abs(M[i, j]) > lim * 0.6 else "#26313C")
    ax.set_xticks(range(len(cols)))
    ax.set_xticklabels(col_labels, rotation=30, ha="right", fontsize=11)
    ax.set_yticks(range(len(exps)))
    ax.set_yticklabels([exp_label(e) for e in exps], fontsize=11)
    ax.axvline(len([c for c in cols if c.startswith("test_")]) - 0.5, color="#26313C", linewidth=1.5)
    fig.colorbar(im, ax=ax, label="Δ mAP@0.5:0.95 vs baseline")
    ax.set_title("表③ 各設定相對 baseline 的 mAP@0.5:0.95 變化（左：CCPD 真實子集｜右：表②擾動 L3）", fontsize=13)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def cmd_render(args) -> None:
    from src.augment import CLAHE_PARAMS, describe_presets

    res_dir = Path(args.results)
    data = load_all(res_dir)
    rep = Path(args.report)
    lines = ["# 表③ 強健性訓練：能不能把表①掉的分補回來？", ""]
    if "baseline" not in data:
        lines += ["**未測。** `results/table3/baseline.json` 不存在——表③ 需要在同一個環境重新評估 baseline "
                  "才能比較。請執行 `notebooks/colab_runner.ipynb` 的表③ cells。", ""]
        lines += ["## 增強與測試擾動的差異（設計，非結果）", ""] + describe_presets()
        rep.write_text("\n".join(lines) + "\n", encoding="utf-8")
        print(f"[table3] 沒有 baseline 結果，只寫出設計說明：{rep}")
        return

    summary = summarize(data)
    (res_dir / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    base_rows = {r["split"]: r for r in data["baseline"]["rows"]}
    real = [s for s in ORDER if s in base_rows]
    pert = [s for s in PERT_SPLITS if s in base_rows]
    missing = [e for e in DISPLAY_ORDER if e not in data]

    lines += [
        "每個設定與 baseline 相比，**設定檔只改一個因素**（見下方「訓練規格」），其餘超參、資料切分、seed、epochs 都相同；"
        "**但 baseline 是在不同時間、不同軟體環境訓練的，也沒有在新環境重訓 baseline 當對照**（見「訓練環境差異」），"
        "所以 Δ 裡混有環境差異與訓練隨機性，不全是設定本身的效果。",
        f"格式：`數值 (Δ vs baseline 標記)`；▲ / ▼ = |Δ| ≥ {THRESH}（事先定的門檻），≈ = 差異小於門檻，不解讀。",
        "",
        "**主要評估是 CCPD 的真實子集**（每子集 2000 張，跟表①同一份）；合成擾動只是輔助。",
        "",
    ]
    if missing:
        lines += [f"未測的設定：{', '.join(exp_label(e) for e in missing)}（結果檔不存在）。", ""]

    lines += ["## 摘要", "",
              "| 設定 | 7 個非 Base 真實子集平均 Δ mAP@0.5:0.95 | 真實子集 ▲/▼（8 格） | 全部 ▲ 數 | 全部 ▼ 數 | 比較格數 |",
              "|---|---:|---:|---:|---:|---:|"]
    for e, m in summary["models"].items():
        md = m["mean_delta_map50_95_real_nonbase"]
        ru, rd = real_counts(data, e, real)
        lines.append(f"| {exp_label(e)} | {md:+.4f} | {ru}/{rd} | {m['n_up']} | {m['n_down']} | {m['n_compared']} |"
                     if md is not None else f"| {exp_label(e)} | 未測 | | | | |")
    lines += ["", "「全部」包含 16 個合成擾動格；看真實資料請看「真實子集 ▲/▼」。", ""]
    lines += render_selection(summary)
    lines += render_testtime_note(summary)

    lines += ["## 真實子集：mAP@0.5:0.95（主要指標）", ""] + _table(data, real, "map50_95", lambda s: LABELS.get(s, s))
    lines += ["", "## 真實子集：mAP@0.5（次要指標）", ""] + _table(data, real, "map50", lambda s: LABELS.get(s, s))
    lines += ["", f"## 合成擾動（表② 同一批 val 前 {data['baseline'].get('n_pert_images')} 張）：mAP@0.5:0.95", "",
              "霧、雨、感測器雜訊三個維度**完全沒有出現在訓練增強裡**，是真正沒見過的退化。", ""]
    lines += _table(data, pert, "map50_95", pert_label)
    lines += ["", "## 合成擾動：mAP@0.5", ""] + _table(data, pert, "map50", pert_label)
    lines += render_cross_table2(data)
    lines += ["", "## 重複性（第二個 seed）", ""] + render_seed_check(data)
    lines += ["", "## 訓練規格（設定檔層面只改一個因素）", ""] + render_spec(data)
    lines += ["", "## 訓練環境差異", ""] + render_env_diff(data)
    lines += ["", "## 增強與測試擾動的差異（避免評估洩漏）", ""] + describe_presets()
    lines += ["", f"CLAHE 參數：clip_limit={CLAHE_PARAMS['clip_limit']}、tile_grid={CLAHE_PARAMS['tile_grid']}，"
              "作用在最終 640×640 網路輸入的 LAB L 通道；訓練與測試都套用。"
              "「baseline + 測試端 CLAHE」是同一顆 baseline 權重只在測試時加 CLAHE，用來分辨"
              "改善是來自「前處理本身」還是「用前處理後的影像重新訓練」。"]
    lines += ["", "---", "", "**來源**："]
    for e, d in data.items():
        env = d.get("env") or {}
        lines.append(f"- `{d['_path'].name}`：評估 commit `{env.get('git_hash', '?')}`，"
                     f"ultralytics {env.get('ultralytics', '?')}，{env.get('gpu', 'CPU')}")
    lines += ["", "所有數字由 `src/eval_table3.py` 直接從 ultralytics 回傳值寫入，未經人工調整。"]
    rep.write_text("\n".join(lines) + "\n", encoding="utf-8")

    fig_p = Path(args.fig)
    render_figure(data, summary, fig_p)
    print(f"[table3] 寫入 {rep}\n         {fig_p}\n         {res_dir / 'summary.json'}")


def main() -> None:
    ap = argparse.ArgumentParser(description="表③ 強健性訓練評估")
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--exp", required=True)
    r.add_argument("--weights", required=True)
    r.add_argument("--ds", default="workspace/ds")
    r.add_argument("--preprocess", default=None, choices=[None, "clahe"],
                   help="預設從權重旁的 meta.json 讀；baseline_testclahe 這種『只在測試端加』的情況才手動指定")
    r.add_argument("--val-split", default="val")
    r.add_argument("--n-pert", type=int, default=300, help="跟表② 相同：val 前 300 張")
    r.add_argument("--seed", type=int, default=0)
    r.add_argument("--skip-pert", action="store_true")
    r.add_argument("--imgsz", type=int, default=640)
    r.add_argument("--device", default=None)
    r.add_argument("--out", default=str(OUT_DIR))
    r.add_argument("--force", action="store_true")
    g = sub.add_parser("render")
    g.add_argument("--results", default=str(OUT_DIR))
    g.add_argument("--report", default=str(REPO_ROOT / "reports" / "table3_robustness.md"))
    g.add_argument("--fig", default=str(REPO_ROOT / "results" / "figs" / "table3_delta_heatmap.png"))
    args = ap.parse_args()
    cmd_run(args) if args.cmd == "run" else cmd_render(args)


if __name__ == "__main__":
    main()
