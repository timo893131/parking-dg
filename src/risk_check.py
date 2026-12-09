"""場域風險預檢 CLI：給一個資料夾的新場域圖片（**不需要標註**），輸出風險等級與依據。

    python -m src.risk_check path/to/new_site_images/
    python -m src.risk_check path/to/new_site_images/ --json out.json

判斷流程（全部可追溯到 results/site_risk.json，也就是表⑤ 的驗證結果）：
1. 對資料夾每張圖跑 baseline，算三個無標註指標（conf_mean / conf_entropy / feat_fd，定義見 src/risk.py）
2. 從表⑤ 的驗證結果挑「主要依據指標」：方向符合預期、bootstrap 95% CI 不含 0 的指標中 |ρ| 最大者。
   **一個都不合格就不給等級**，只輸出指標值——寧可說「不知道」也不要假裝有把握
3. 在已知的 24 個條件裡找主要指標最接近的 3 個，取它們實際 mAP@0.5:0.95 的中位數當「參考值」
4. 等級（相對 Base 條件的 mAP@0.5:0.95）：參考值 ≥ 90% → 低；≥ 75% → 中；其餘 → 高
5. 另外列出信心最低的 5 張圖，讓工程師先看這幾張

限制（每次輸出都會印）：只能排序、不能給精確 mAP；驗證只用了 CCPD 的條件；圖片少於 30 張時結果不穩。
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from src.risk import METRICS, list_images, predict_images, proxies, split_label
from src.utils import REPO_ROOT, pick_device

LEVELS = [(0.90, "低"), (0.75, "中"), (0.0, "高")]
MIN_IMAGES = 30
K = 3


def load_calibration(calib_json: Path, ref_npz: Path | None) -> tuple[dict | None, dict | None]:
    calib = json.loads(calib_json.read_text(encoding="utf-8")) if calib_json.exists() else None
    ref = None
    if ref_npz is None and calib is not None:
        ref_npz = calib_json.parent / calib.get("ref_npz", "site_risk_ref.npz")
    if ref_npz is not None and ref_npz.exists():
        z = np.load(ref_npz)
        ref = {"mu": z["mu"].astype(np.float64), "sigma": z["sigma"].astype(np.float64)}
    return calib, ref


def pick_primary(calib: dict) -> tuple[str | None, dict]:
    """方向正確且 CI 不含 0 的指標中 |ρ| 最大者；回傳 (指標名, 各指標的合格判定)。"""
    verdict = {}
    for m, meta in METRICS.items():
        c = calib["corr"].get("all", {}).get("map50_95", {}).get(m)
        if not c:
            verdict[m] = {"ok": False, "why": "沒有驗證結果"}
            continue
        right_dir = np.sign(c["rho"]) == meta["expect"]
        ci_ok = not (c["ci95"][0] <= 0 <= c["ci95"][1])
        verdict[m] = {"ok": bool(right_dir and ci_ok), "rho": c["rho"], "ci95": c["ci95"], "n": c["n"],
                      "why": "合格" if right_dir and ci_ok else ("方向與預期相反" if not right_dir else "95% CI 含 0")}
    ok = [m for m, v in verdict.items() if v["ok"]]
    return (max(ok, key=lambda m: abs(verdict[m]["rho"])) if ok else None), verdict


def assess(max_confs: np.ndarray, feats: np.ndarray, calib: dict | None, ref: dict | None) -> dict:
    """純計算（不跑模型），CLI 與 Gradio demo 共用。"""
    res = {"proxies": proxies(max_confs, feats, ref), "level": None, "warnings": []}
    n = res["proxies"]["n_images"]
    if n < MIN_IMAGES:
        res["warnings"].append(f"只有 {n} 張圖（建議 ≥ {MIN_IMAGES}），結果不穩定")
    if calib is None:
        res["warnings"].append("找不到 results/site_risk.json（表⑤ 驗證結果），只能輸出指標值，無法給等級")
        return res

    known = [r for r in calib["rows"] if r.get("map50_95") is not None]
    base = next((r for r in known if r["split"] == "test_base"), None)
    primary, verdict = pick_primary(calib)
    res.update({"primary": primary, "verdict": verdict, "base_map50_95": base["map50_95"] if base else None})
    if primary is None:
        res["warnings"].append("表⑤ 驗證中沒有任何指標達到可用標準（方向正確且 95% CI 不含 0），不給等級")
        return res
    if primary not in res["proxies"]:
        res["warnings"].append(f"主要依據 {primary} 無法計算（缺 results/site_risk_ref.npz），不給等級")
        return res

    v = res["proxies"][primary]
    near = sorted((r for r in known if r.get(primary) is not None), key=lambda r: abs(r[primary] - v))[:K]
    est = float(np.median([r["map50_95"] for r in near]))
    vals = np.array([r[primary] for r in known if r.get(primary) is not None])
    worse = (vals > v).mean() if METRICS[primary]["expect"] > 0 else (vals < v).mean()
    ratio = est / base["map50_95"] if base else None
    level = next(lab for th, lab in LEVELS if ratio is not None and ratio >= th) if ratio is not None else None
    res.update({
        "level": level,
        "reference_map50_95": round(est, 4),
        "reference_ratio_to_base": round(ratio, 3) if ratio is not None else None,
        "neighbors": [{"condition": split_label(r["split"]), primary: r[primary], "map50_95": r["map50_95"]}
                      for r in near],
        "share_of_known_conditions_scoring_better": round(float(worse), 3),
    })
    if abs(verdict[primary]["rho"]) < 0.4:
        res["warnings"].append(f"主要依據 {primary} 的相關性只有中等以下（ρ={verdict[primary]['rho']:+.2f}），等級僅供參考")
    return res


def format_report(folder: Path, res: dict, worst: list[tuple[str, float]]) -> str:
    p = res["proxies"]
    L = [f"場域風險預檢：{folder}", "=" * 60,
         f"張數 {p['n_images']}（無偵測 {p['n_images_no_detection']} 張）",
         f"conf_mean    = {p['conf_mean']:.4f}",
         f"conf_entropy = {p['conf_entropy']:.4f}",
         f"feat_fd      = {p['feat_fd']:.3f}" if "feat_fd" in p else "feat_fd      = 未測（缺參考分佈）", ""]
    if res.get("level"):
        prim = res["primary"]
        vd = res["verdict"][prim]
        L += [f"風險等級：【{res['level']}】",
              f"依據：{prim}（表⑤ 驗證 ρ={vd['rho']:+.2f}，95% CI [{vd['ci95'][0]:+.2f}, {vd['ci95'][1]:+.2f}]，n={vd['n']}）",
              f"  最接近的已知條件：" + "；".join(f"{nb['condition']}（mAP@0.5:0.95={nb['map50_95']:.3f}）"
                                                for nb in res["neighbors"]),
              f"  參考 mAP@0.5:0.95 ≈ {res['reference_map50_95']:.3f}（Base 的 {res['reference_ratio_to_base']:.0%}；"
              f"≥90% 低、≥75% 中、其餘高）",
              f"  已知條件中有 {res['share_of_known_conditions_scoring_better']:.0%} 的指標比這批好"]
    else:
        L.append("風險等級：不給（見下方警告）")
    if res.get("verdict"):
        L += ["", "各指標在表⑤ 的驗證結果："]
        for m, v in res["verdict"].items():
            L.append(f"  {m:13s} {v['why']}" + (f"（ρ={v['rho']:+.2f}, CI [{v['ci95'][0]:+.2f}, {v['ci95'][1]:+.2f}]）"
                                                 if "rho" in v else ""))
    if worst:
        L += ["", "信心最低的圖（建議先人工檢查）："] + [f"  {c:.3f}  {n}" for n, c in worst]
    if res["warnings"]:
        L += ["", "⚠️ " + "\n⚠️ ".join(res["warnings"])]
    L += ["", "限制：只能做風險排序，不能換算成精確 mAP；驗證只用了 CCPD 的 24 個條件（中國車牌、非獨立樣本）。"]
    return "\n".join(L)


def main() -> None:
    ap = argparse.ArgumentParser(description="無標註場域風險預檢")
    ap.add_argument("folder")
    ap.add_argument("--weights", default=str(REPO_ROOT / "runs" / "baseline" / "weights" / "best.pt"))
    ap.add_argument("--calib", default=str(REPO_ROOT / "results" / "site_risk.json"))
    ap.add_argument("--ref", default=None, help="特徵參考分佈 npz，預設取 calib 旁的 site_risk_ref.npz")
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--device", default=None)
    ap.add_argument("--json", default=None, help="另存結構化結果")
    args = ap.parse_args()

    folder = Path(args.folder)
    paths = list_images(folder)
    if not paths:
        raise SystemExit(f"{folder} 底下沒有圖片（jpg/png/bmp）")

    from ultralytics import YOLO

    calib, ref = load_calibration(Path(args.calib), Path(args.ref) if args.ref else None)
    mc, feats = predict_images(YOLO(args.weights), paths, args.imgsz, pick_device(args.device))
    res = assess(mc, feats, calib, ref)
    worst = sorted(zip([p.name for p in paths], mc.tolist()), key=lambda t: t[1])[:5]
    print(format_report(folder, res, worst))
    if args.json:
        res["lowest_confidence_images"] = [{"name": n, "max_conf": c} for n, c in worst]
        Path(args.json).write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
