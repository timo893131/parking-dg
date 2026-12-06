"""場域風險預檢，產出表⑤。

問題：新場域裝機後，不派人去標註，能不能先判斷「這個場域大概會不會出問題」？
做法：只看模型對一批圖片的**輸出與內部特徵**（完全不讀 labels/），算三個無標註代理指標，
再跟已知條件下的真實 mAP@0.5:0.95 做 Spearman 相關，驗證這些指標能不能拿來排序風險。

三個代理指標（全部呈現，不挑好看的；site-risk agent 硬性規定）：
- conf_mean    ：每張圖最高信心偵測框的平均信心（越高越好）
- conf_entropy ：每張圖最高信心的二元熵平均（越高越不確定）
- feat_fd      ：backbone 最後一層（C2PSA，第 10 層）全域平均池化特徵，跟訓練集參考分佈之間的
                 Fréchet 距離（跟影像生成常用的 FID 同一個公式）。越大＝越不像訓練資料。
                 參考分佈 = train split 前 500 張，存成 results/site_risk_ref.npz 給 CLI 用

驗證用的「已知條件」：表① 的 8 個真實子集 + 表② 的 16 個擾動條件（L0 + 5 維 × 3 強度），共 24 個點。
真實 mAP 分別取自 results/baseline_eval.json 與 results/baseline_degradation.json（同一顆 baseline）。

硬性要求：predict 只讀 images/，完全不碰 labels/（tests/test_risk.py 有檢查）。

用法：
    python -m src.risk --weights runs/baseline/weights/best.pt --ds /content/ds       # Colab
    python -m src.risk --from-json results/site_risk.json                             # 只重畫
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from src.eval import LABELS, ORDER, discover_splits
from src.utils import REPO_ROOT, env_info, pick_device

METRICS = {
    "conf_mean": {"label": "conf_mean（信心均值）", "expect": +1},
    "conf_entropy": {"label": "conf_entropy（信心熵）", "expect": -1},
    "feat_fd": {"label": "feat_fd（特徵分佈距離）", "expect": -1},
}
FEAT_LAYER = 10
N_REF = 500
N_BOOT = 2000
PALETTE = {"real": "#4C6C8C", "pert": "#D9622B", "base": "#9AA5B1", "text": "#26313C"}


# --------------------------------------------------------------------------- #
# 無標註指標
# --------------------------------------------------------------------------- #
class FeatureHook:
    """抓第 FEAT_LAYER 層輸出的全域平均池化向量（每張圖一個）。"""

    def __init__(self, yolo_model, layer: int = FEAT_LAYER):
        self.buf: list[np.ndarray] = []
        self.h = yolo_model.model.model[layer].register_forward_hook(self._hook)

    def _hook(self, _m, _i, out):
        t = out[0] if isinstance(out, (list, tuple)) else out
        self.buf.extend(t.float().mean(dim=(2, 3)).cpu().numpy())

    def take(self) -> np.ndarray:
        x, self.buf = np.asarray(self.buf), []
        return x

    def close(self):
        self.h.remove()


def predict_images(model, paths: list[Path], imgsz: int, device: str) -> tuple[np.ndarray, np.ndarray]:
    """回傳 (每張最高信心 [N], 特徵 [N, C])。只讀圖片。"""
    hook = FeatureHook(model)
    max_confs = []
    try:
        for i in range(0, len(paths), 32):
            for r in model.predict([str(p) for p in paths[i:i + 32]], imgsz=imgsz, conf=0.001,
                                   device=device, verbose=False):
                c = r.boxes.conf
                max_confs.append(float(c.max()) if len(c) else 0.0)
        feats = hook.take()
        # GPU 上 predictor 第一次建立時會先做一次暖機 forward（假影像），hook 也會抓到；只保留真實影像的特徵
        feats = feats[-len(max_confs):] if len(feats) > len(max_confs) else feats
    finally:
        hook.close()
    return np.asarray(max_confs), feats


def gaussian_stats(feats: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    return feats.mean(0), np.cov(feats, rowvar=False)


def frechet(mu1, s1, mu2, s2) -> float:
    """Fréchet 距離 ||μ1-μ2||² + tr(Σ1 + Σ2 - 2(Σ1^½ Σ2 Σ1^½)^½)。
    用對稱特徵分解計算（數值穩定、樣本數少於維度時共變異數奇異也沒問題，不依賴 scipy.sqrtm 的版本差異）。"""
    w, v = np.linalg.eigh((s1 + s1.T) / 2)
    root1 = (v * np.sqrt(np.clip(w, 0, None))) @ v.T
    m = root1 @ s2 @ root1
    tr_covmean = np.sqrt(np.clip(np.linalg.eigvalsh((m + m.T) / 2), 0, None)).sum()
    return float(((mu1 - mu2) ** 2).sum() + np.trace(s1) + np.trace(s2) - 2 * tr_covmean)


def proxies(max_confs: np.ndarray, feats: np.ndarray, ref: dict | None) -> dict:
    p = np.clip(max_confs, 1e-9, 1 - 1e-9)
    ent = -(p * np.log2(p) + (1 - p) * np.log2(1 - p))
    out = {"n_images": int(len(max_confs)),
           "n_images_no_detection": int((max_confs == 0.0).sum()),
           "conf_mean": round(float(max_confs.mean()), 5),
           "conf_entropy": round(float(ent.mean()), 5)}
    if ref is not None and len(feats) > 1:
        mu, s = gaussian_stats(feats)
        out["feat_fd"] = round(frechet(mu, s, ref["mu"], ref["sigma"]), 5)
    return out


def list_images(d: Path) -> list[Path]:
    return sorted(p for p in d.iterdir() if p.suffix.lower() in (".jpg", ".jpeg", ".png", ".bmp"))


# --------------------------------------------------------------------------- #
# 統計
# --------------------------------------------------------------------------- #
def spearman_with_ci(x, y, n_boot: int = N_BOOT, seed: int = 0) -> dict:
    """Spearman ρ、p 值，以及對「資料點」做 bootstrap 的 95% 信賴區間。"""
    from scipy.stats import spearmanr

    x, y = np.asarray(x, float), np.asarray(y, float)
    rho, p = spearmanr(x, y)
    rng = np.random.default_rng(seed)
    boots = []
    for _ in range(n_boot):
        idx = rng.integers(0, len(x), len(x))
        if len(set(idx)) < 3:
            continue
        r, _ = spearmanr(x[idx], y[idx])
        if np.isfinite(r):
            boots.append(r)
    lo, hi = (np.percentile(boots, [2.5, 97.5]) if boots else (np.nan, np.nan))
    return {"rho": round(float(rho), 4), "p_value": round(float(p), 4),
            "ci95": [round(float(lo), 4), round(float(hi), 4)], "n": int(len(x))}


def strength(rho: float) -> str:
    a = abs(rho)
    return "強" if a >= 0.7 else "中" if a >= 0.4 else "弱"


def compute_correlations(rows: list[dict]) -> dict:
    out = {}
    groups = {"all": rows, "real": [r for r in rows if r["kind"] == "real"],
              "pert": [r for r in rows if r["kind"] == "pert"]}
    for g, rs in groups.items():
        out[g] = {}
        for target in ("map50_95", "map50"):
            out[g][target] = {}
            for m in METRICS:
                pts = [(r[m], r[target]) for r in rs if r.get(m) is not None and r.get(target) is not None]
                if len(pts) >= 4:
                    xs, ys = zip(*pts)
                    out[g][target][m] = spearman_with_ci(xs, ys)
    return out


# --------------------------------------------------------------------------- #
# 取得真實 mAP（只用於驗證，不參與指標計算）
# --------------------------------------------------------------------------- #
def load_truth(eval_json: Path, deg_json: Path) -> dict[str, dict]:
    truth = {}
    for r in json.loads(eval_json.read_text(encoding="utf-8"))["rows"]:
        truth[r["split"]] = {"map50": r["map50"], "map50_95": r["map50_95"]}
    if deg_json.exists():
        d = json.loads(deg_json.read_text(encoding="utf-8"))
        for r in d["rows"]:
            truth[r["split"]] = {"map50": r["map50"], "map50_95": r["map50_95"]}
        if d.get("l0_row"):
            truth["pert_none_L0"] = {"map50": d["l0_row"]["map50"], "map50_95": d["l0_row"]["map50_95"]}
    return truth


# --------------------------------------------------------------------------- #
# 報告
# --------------------------------------------------------------------------- #
def split_label(s: str) -> str:
    if s.startswith("test_"):
        return LABELS.get(s, s)
    if s == "pert_none_L0":
        return "擾動 L0（無擾動）"
    from src.eval_degradation import DIM_LABELS

    dim, lv = s[len("pert_"):].rsplit("_", 1)
    return f"擾動：{DIM_LABELS.get(dim, dim)} {lv}"


def render_table(d: dict, src_json: Path) -> str:
    rows, corr, env = d["rows"], d["corr"], d["env"]
    out = ["# 表⑤ 場域風險預檢（無標註代理指標）", "",
           f"模型：`{d['exp']}`（同表①）。三個指標**完全不讀標註**，只看模型對該批圖片的輸出與 backbone 特徵。"
           f"驗證用 {len(rows)} 個已知條件（表①真實子集 + 表②擾動條件），真實 mAP 只拿來算相關，不參與指標計算。", "",
           "## 相關性（Spearman ρ，主要對象 mAP@0.5:0.95）", "",
           "| 驗證集合 | 代理指標 | n | ρ | 95% CI（bootstrap） | p | 方向符合預期？ | 強度 |",
           "|---|---|---:|---:|---|---:|---|---|"]
    gname = {"all": "全部（真實+擾動）", "real": "只有真實子集", "pert": "只有合成擾動"}
    for g in ("all", "real", "pert"):
        for m, meta in METRICS.items():
            c = corr.get(g, {}).get("map50_95", {}).get(m)
            if not c:
                out.append(f"| {gname[g]} | {m} | — | 未測 | | | | |")
                continue
            ok = np.sign(c["rho"]) == meta["expect"]
            ci_has0 = c["ci95"][0] <= 0 <= c["ci95"][1]
            out.append(f"| {gname[g]} | {m} | {c['n']} | {c['rho']:+.3f} | [{c['ci95'][0]:+.2f}, {c['ci95'][1]:+.2f}]"
                       f"{'（含 0）' if ci_has0 else ''} | {c['p_value']:.4f} | "
                       f"{'✅' if ok else '⚠️ 相反'}（預期{'正' if meta['expect'] > 0 else '負'}） | {strength(c['rho'])} |")
    out += ["", "對 mAP@0.5（次要）的 ρ：" + "；".join(
        f"{m} {corr['all']['map50'][m]['rho']:+.3f}" for m in METRICS if m in corr.get("all", {}).get("map50", {})), ""]

    out += ["## 各條件的指標值", "",
            "| 條件 | 張數 | 無偵測張數 | conf_mean | conf_entropy | feat_fd | 實際 mAP@0.5:0.95 | 實際 mAP@0.5 |",
            "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for r in rows:
        fd = f"{r['feat_fd']:.3f}" if r.get("feat_fd") is not None else "未測"
        m95 = f"{r['map50_95']:.4f}" if r.get("map50_95") is not None else "未測"
        m50 = f"{r['map50']:.4f}" if r.get("map50") is not None else "未測"
        out.append(f"| {split_label(r['split'])} | {r['n_images']} | {r['n_images_no_detection']} | {r['conf_mean']:.4f} | "
                   f"{r['conf_entropy']:.4f} | {fd} | {m95} | {m50} |")

    out += ["", "## 怎麼解讀（誠實版）", "",
            "- **樣本少且不獨立**：真實子集只有 8 個，而且 CCPD 官方子集彼此有重疊；16 個擾動條件都來自同一批 val 300 張，"
            "只是退化方式不同。所以 24 個點不是 24 個獨立場域，p 值會偏樂觀，**以 bootstrap 信賴區間為準**。",
            "- **用途是排序，不是預測精確 mAP**：ρ 衡量「排序一致性」，就算 ρ 高，也只能說「指標差的場域通常比較差」，"
            "不能用它換算出一個 mAP 數字。",
            "- **相關性弱時的可能原因**：(1) 信心指標在模型「很有把握地框歪」時失效——mAP@0.5:0.95 掉分主要來自框不準"
            "（見 `reports/failure_analysis.md`），而框不準不一定伴隨低信心；(2) 特徵距離量的是「影像看起來多不一樣」，"
            "有些變化（例如 Weather）距離大但模型不怕；(3) 真實子集間 mAP 差距小、點又少，排序容易被雜訊翻轉。",
            "- **要真的上線用**，需要拿實際場域（不同桿位、路段、時段）的少量標註資料重新驗證門檻。", "",
            "---", "",
            f"**來源**：`{src_json.name}`（指標）＋ `{Path(d['eval_json']).name}`、`{Path(d['deg_json']).name}`（真實 mAP）"
            f"　**commit**：`{env.get('git_hash', 'unknown')}`　**ultralytics**：{env.get('ultralytics', 'n/a')}", "",
            "指標由 `src/risk.py` 直接從 ultralytics 推論結果與 backbone 特徵計算，未讀取任何標註；未經人工調整。"]
    return "\n".join(out) + "\n"


def render_figure(d: dict, out_path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from src.utils import setup_plot_fonts

    setup_plot_fonts()
    rows = [r for r in d["rows"] if r.get("map50_95") is not None]
    metrics = [m for m in METRICS if any(r.get(m) is not None for r in rows)]
    fig, axes = plt.subplots(1, len(metrics), figsize=(5.6 * len(metrics), 5.4))
    axes = np.atleast_1d(axes)
    for ax, m in zip(axes, metrics):
        for kind, color, lab in (("real", PALETTE["real"], "CCPD 真實子集"), ("pert", PALETTE["pert"], "表② 擾動條件")):
            pts = [r for r in rows if r["kind"] == kind and r.get(m) is not None]
            ax.scatter([r[m] for r in pts], [r["map50_95"] for r in pts], c=color, s=70, label=lab,
                       edgecolors=PALETTE["text"], linewidths=0.5, zorder=3)
            if kind == "real":
                for r in pts:
                    ax.annotate(LABELS.get(r["split"], r["split"]).split("（")[0], (r[m], r["map50_95"]),
                                textcoords="offset points", xytext=(5, 4), fontsize=9, color=PALETTE["text"])
        c = d["corr"]["all"]["map50_95"].get(m)
        if c:
            ax.set_title(f"{METRICS[m]['label']}\nρ={c['rho']:+.2f}  95%CI [{c['ci95'][0]:+.2f}, {c['ci95'][1]:+.2f}]  n={c['n']}",
                         fontsize=12)
        ax.set_xlabel(m, fontsize=12)
        ax.set_ylabel("實際 mAP@0.5:0.95", fontsize=12)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
    axes[0].legend(fontsize=10, loc="lower right")
    fig.suptitle(f"表⑤ 場域風險預檢 — {d['exp']}（無標註指標 vs 實際 mAP@0.5:0.95）", fontsize=14)
    fig.text(0.01, 0.01, f"來源: site_risk.json  commit: {d['env'].get('git_hash', 'unknown')}", fontsize=9)
    fig.tight_layout(rect=(0, 0.03, 1, 0.92))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def write_outputs(d: dict, json_p: Path, smoke: bool) -> None:
    json_p.write_text(json.dumps(d, indent=2, ensure_ascii=False), encoding="utf-8")
    rep = REPO_ROOT / "reports" / ("smoke_table5.md" if smoke else "table5_site_risk.md")
    rep.write_text(render_table(d, json_p), encoding="utf-8")
    fig_p = REPO_ROOT / "results" / "figs" / ("smoke_site_risk_scatter.png" if smoke else "site_risk_scatter.png")
    render_figure(d, fig_p)
    print(f"[risk] 寫入\n  {json_p}\n  {rep}\n  {fig_p}")


def main() -> None:
    ap = argparse.ArgumentParser(description="場域風險預檢（表⑤）")
    ap.add_argument("--weights", required=False)
    ap.add_argument("--ds", default="workspace/ds")
    ap.add_argument("--eval-json", default="results/baseline_eval.json")
    ap.add_argument("--deg-json", default="results/baseline_degradation.json")
    ap.add_argument("--exp", default=None)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--device", default=None)
    ap.add_argument("--out", default="results")
    ap.add_argument("--n-ref", type=int, default=N_REF)
    ap.add_argument("--from-json", default=None)
    args = ap.parse_args()

    if args.from_json:
        d = json.loads(Path(args.from_json).read_text(encoding="utf-8"))
        write_outputs(d, Path(args.from_json), d["exp"].startswith("smoke"))
        return
    if not args.weights:
        raise SystemExit("--weights 為必填（除非用 --from-json）")

    ds_root = Path(args.ds)
    exp = args.exp or Path(args.weights).parent.parent.name
    device = pick_device(args.device)
    splits = discover_splits(ds_root)
    splits += sorted(p.name for p in (ds_root / "images").iterdir() if p.is_dir() and p.name.startswith("pert_"))

    from ultralytics import YOLO

    model = YOLO(args.weights)

    # 訓練集參考分佈（train 前 n_ref 張；只用圖片）
    ref_paths = list_images(ds_root / "images" / "train")[: args.n_ref]
    _, ref_feats = predict_images(model, ref_paths, args.imgsz, device)
    ref = dict(zip(("mu", "sigma"), gaussian_stats(ref_feats)))
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    smoke = exp.startswith("smoke")
    ref_p = out_dir / ("smoke_site_risk_ref.npz" if smoke else "site_risk_ref.npz")
    np.savez_compressed(ref_p, mu=ref["mu"].astype(np.float32), sigma=ref["sigma"].astype(np.float32),
                        n=len(ref_paths), layer=FEAT_LAYER)

    truth = load_truth(Path(args.eval_json), Path(args.deg_json))
    # 表② 有真實 mAP 的擾動條件，影像必須都在 ds 裡；少了就停（例如新 VM 上表② 被跳過、擾動 split 沒重建），
    # 不默默用較少的點算相關性
    missing = sorted(k for k in truth if k.startswith("pert_") and k not in splits)
    if missing:
        raise SystemExit(f"{ds_root / 'images'} 缺少擾動 split：{missing}（先用 src.perturb 重建，見 notebook Cell 13）")
    rows = []
    for s in splits:
        mc, feats = predict_images(model, list_images(ds_root / "images" / s), args.imgsz, device)
        row = {"split": s, "kind": "pert" if s.startswith("pert_") else "real", **proxies(mc, feats, ref)}
        row.update(truth.get(s, {"map50": None, "map50_95": None}))
        rows.append(row)
        print(f"  {s:22s} conf_mean={row['conf_mean']:.4f} entropy={row['conf_entropy']:.4f} "
              f"fd={row.get('feat_fd', float('nan')):.3f} mAP50-95={row['map50_95']}")

    ordered = [r for s in ORDER for r in rows if r["split"] == s] + [r for r in rows if r["kind"] == "pert"]
    d = {"exp": exp, "weights": args.weights, "eval_json": args.eval_json, "deg_json": args.deg_json,
         "feat_layer": FEAT_LAYER, "n_ref": len(ref_paths), "ref_npz": ref_p.name, "env": env_info(),
         "rows": ordered, "corr": compute_correlations([r for r in ordered if r.get("map50_95") is not None])}
    write_outputs(d, out_dir / ("smoke_site_risk.json" if smoke else "site_risk.json"), smoke)


if __name__ == "__main__":
    main()
