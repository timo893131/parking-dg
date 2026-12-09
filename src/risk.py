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


COLLAPSE_NO_DET = 0.10   # 審查後才加的敏感度分析規則（看過結果才定，不是事先定）：≥10% 圖片完全沒有偵測框＝「崩壞條件」，用於敏感度分析


def fmt_p(p: float) -> str:
    return "<0.0001" if p < 0.0001 else f"{p:.4f}"


def collapsed(rows: list[dict]) -> list[dict]:
    return [r for r in rows if r["n_images"] and r["n_images_no_detection"] / r["n_images"] >= COLLAPSE_NO_DET]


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


def sensitivity_section(rows: list[dict]) -> list[str]:
    """剔除「崩壞條件」（規則見 COLLAPSE_NO_DET；這條規則是看過表⑤ 結果、依審查意見才加的）後重算相關，檢查 ρ 是否只靠少數極端點撐起。"""
    bad = collapsed(rows)
    if not bad:
        return []
    keep = [r for r in rows if r not in bad and r.get("map50_95") is not None]
    corr = compute_correlations(keep)
    gname = {"all": "全部（真實+擾動）", "real": "只有真實子集", "pert": "只有合成擾動"}
    out = ["## 敏感度：剔除崩壞條件後", "",
           f"規則（**看過結果後、依審查意見才加的**，用來檢驗 ρ 是否靠少數極端點撐起，不是事先登記的分析）："
           f"≥{COLLAPSE_NO_DET:.0%} 圖片完全沒有偵測框的條件視為「崩壞」。本表符合的有："
           + "、".join(f"{split_label(r['split'])}（{r['n_images_no_detection']}/{r['n_images']}）" for r in bad)
           + "。剔除後重算：", "",
           "| 驗證集合 | 代理指標 | n | ρ | 95% CI（bootstrap） |", "|---|---|---:|---:|---|"]
    for g in ("all", "pert"):
        for m in METRICS:
            c = corr.get(g, {}).get("map50_95", {}).get(m)
            if c:
                h0 = c["ci95"][0] <= 0 <= c["ci95"][1]
                out.append(f"| {gname[g]} | {m} | {c['n']} | {c['rho']:+.3f} | [{c['ci95'][0]:+.2f}, {c['ci95'][1]:+.2f}]"
                           f"{'（含 0）' if h0 else ''} |")
    out += ["", "崩壞條件都在合成擾動組，「只有真實子集」不受影響，不重列；也就是說，「抓得到明顯失效」這件事只由這幾個合成條件支撐，"
            "真實子集裡沒有崩壞的例子。上表若 CI 變成含 0，代表該指標的相關主要來自"
            "「明顯崩壞 vs 其他」的粗分；在 mAP 中段（輕微到中度退化）的排序能力沒有被證明。", ""]
    return out


def entropy_evidence(rows: list[dict], corr: dict) -> str:
    bad = collapsed(rows)
    if not bad:
        return ""
    keep = [r for r in rows if r not in bad and r.get("map50_95") is not None]
    c = compute_correlations(keep).get("all", {}).get("map50_95", {}).get("conf_entropy")
    c0 = corr.get("all", {}).get("map50_95", {}).get("conf_entropy")
    r_real = corr.get("real", {}).get("map50_95", {}).get("conf_entropy")
    if not (c and c0):
        return ""
    return (f"證據：剔除崩壞條件後，全部集合的 ρ 從 {c0['rho']:+.3f} 變成 {c['rho']:+.3f}"
            + (f"；只看真實子集（沒有崩壞條件）時 ρ={r_real['rho']:+.3f}，方向符合預期。" if r_real else "。"))


def rerun_gap_text(deg_p: Path, rows: list[dict]) -> str:
    """表② 兩次執行（archive 裡的舊版 vs 現在的）在擾動條件上的最大差，分別對兩個 mAP 指標。"""
    import json as _json
    arch = sorted(deg_p.parent.glob(f"archive/{deg_p.stem}_*.json"))
    if not arch:
        return ""
    new = {r["split"]: r for r in _json.loads(deg_p.read_text(encoding="utf-8"))["rows"]}
    old = {r["split"]: r for r in _json.loads(arch[-1].read_text(encoding="utf-8"))["rows"]}
    parts, worst = [], set()
    for k, lab in (("map50_95", "mAP@0.5:0.95"), ("map50", "mAP@0.5")):
        diffs = [(abs(new[s][k] - old[s][k]), s) for s in new if s in old and new[s].get(k) is not None and old[s].get(k) is not None]
        if diffs:
            dmax, smax = max(diffs)
            parts.append(f"{lab} 最大差 {dmax:.4f}（{split_label(smax)}）")
            worst.add(smax)
    if not parts:
        return ""
    return (f"表② 兩次執行（`{arch[-1].name}` vs `{deg_p.name}`）在擾動條件上：" + "、".join(parts)
            + "。這是兩次生成的影像可能不同時的誤差量級。"
            + ("差最大的條件也是敏感度一節剔除的崩壞條件，也就是對 ρ 影響最大的點。"
               if worst & {r["split"] for r in collapsed(rows)} else ""))


def data_notes(d: dict) -> list[str]:
    """「怎麼解讀」裡跟資料有關的說明，全部由 rows 算出來，不寫死任何條件名稱（避免文字跟數字對不上）。"""
    rows, corr = d["rows"], d["corr"]
    notes = []
    # (1) conf_entropy 方向相反：模型對大部分圖片完全不出框時，最高信心≈0，二元熵也≈0，熵反而跟著 mAP 一起掉
    rev = [g for g in ("all", "real", "pert")
           if (c := corr.get(g, {}).get("map50_95", {}).get("conf_entropy")) and np.sign(c["rho"]) != METRICS["conf_entropy"]["expect"]]
    if rev:
        give_up = [r for r in rows if r["n_images"] and r["n_images_no_detection"] / r["n_images"] >= 0.1]
        ex = "、".join(f"{split_label(r['split'])}（{r['n_images_no_detection']}/{r['n_images']} 張無偵測，熵 {r['conf_entropy']:.3f}）"
                      for r in give_up)
        notes.append("- **conf_entropy 方向相反的機制**：熵是對「每張圖的最高信心」算二元熵，最高信心接近 0（模型直接放棄、"
                     "不出框）時熵也接近 0，看起來反而「很確定」。" + (f"本表中 {ex} 就是這種情況，把熵拉低、也把 mAP 拉低，"
                     "所以在含這些條件的集合裡 ρ 變正。" if ex else "") + entropy_evidence(rows, corr) + "因此 conf_entropy 不能單獨使用。")
    # (2) 特徵距離大、mAP 卻幾乎沒掉（相對同批圖片的 L0）
    l0 = next((r for r in rows if r["split"] == "pert_none_L0" and r.get("map50_95") is not None), None)
    if l0:
        big = [r for r in rows if r["kind"] == "pert" and r.get("feat_fd") is not None and r.get("map50_95") is not None
               and r["feat_fd"] >= 1.0 and r["map50_95"] >= l0["map50_95"] - 0.01]
        if big:
            notes.append("- **特徵距離大不等於會掉分**：" + "、".join(
                f"{split_label(r['split'])}（feat_fd {r['feat_fd']:.2f}，mAP@0.5:0.95 {r['map50_95']:.4f}）" for r in big)
                + f" 跟同一批圖片的 L0（feat_fd {l0['feat_fd']:.2f}，mAP@0.5:0.95 {l0['map50_95']:.4f}）比，影像分佈明顯偏移，"
                "但模型幾乎不受影響。feat_fd 量的是「多不像訓練資料」，不是「模型會不會錯」。")
    # (3) 信心指標看不到框不準
    fa = REPO_ROOT / "reports" / "failure_analysis.md"
    notes.append("- **信心指標看不到「很有把握地框歪」**：mAP@0.5 在多數條件接近飽和，mAP@0.5:0.95 的落差主要來自框的位置精度，"
                 "而框不準不一定伴隨低信心" + ("（失敗案例見 `reports/failure_analysis.md`）。" if fa.exists()
                                             else "（失敗案例分析待表③ 訓練完成後產出）。"))
    notes.append("- **真實子集只有 8 個點**：子集間 mAP 差距不大，排序容易被雜訊翻轉，CI 很寬。")
    # feat_fd 的尺度受張數影響（Fréchet 距離在小樣本下向上偏差）
    nset = sorted({r["n_images"] for r in rows})
    if len(nset) > 1:
        base = next((r for r in rows if r["split"] == "test_base"), None)
        l0 = next((r for r in rows if r["split"] == "pert_none_L0"), None)
        ex = (f"例如 Base（{base['n_images']} 張）feat_fd {base['feat_fd']:.3f}，同分佈的 L0（{l0['n_images']} 張）"
              f"是 {l0['feat_fd']:.3f}，兩組的數值不能直接比。" if base and l0 and base.get("feat_fd") is not None
              and l0.get("feat_fd") is not None else "")
        notes.append(f"- **feat_fd 受張數影響**：真實子集與擾動條件的張數不同（{'／'.join(map(str, nset))} 張），"
                     f"Fréchet 距離的估計會隨張數改變。{ex}「全部」那組把兩種張數混在一起算 ρ。"
                     "`src.risk_check` 用在只有幾十張的資料夾時，feat_fd 也可能因樣本少而偏高。")
    notes.append(f"- **參考分佈**：train 依檔名排序的前 {d.get('n_ref', N_REF)} 張（可重現、但不是隨機抽樣；"
                 "CCPD 檔名開頭是區域編碼，可能偏向部分區域）。與 24 個驗證條件零重疊（train/val/test 互斥，見 data_sanity_colab）。")
    # (4) 擾動影像的再現性：表⑤ 的擾動影像是重新生成的，真實 mAP 來自另一次執行
    deg_p = Path(d["deg_json"]) if Path(d["deg_json"]).is_absolute() else REPO_ROOT / d["deg_json"]
    if deg_p.exists():
        import json as _json
        de = _json.loads(deg_p.read_text(encoding="utf-8")).get("env", {})
        keys = ("albumentations", "opencv", "numpy")
        cur = {k: d["env"].get(k) for k in keys}
        old = {k: de.get(k) for k in keys}
        if old != cur or de.get("git_hash") != d["env"].get("git_hash"):
            fmt = lambda e: "、".join(f"{k} {v or '未記錄'}" for k, v in e.items())
            notes.append(f"- **擾動影像的再現性**：本表的擾動影像是在這次執行中用同一函式、同 seed 重新生成的（{fmt(cur)}），"
                         f"而擾動條件的真實 mAP 取自 `{deg_p.name}`（commit `{de.get('git_hash', 'unknown')}`，{fmt(old)}）。"
                         + ("那次執行沒有記錄套件版本，無法證明兩次生成的影像逐像素相同；" if any(v is None for v in old.values())
                            else "")
                         + rerun_gap_text(deg_p, rows) + (f"另外，代理指標在 {d['env'].get('torch', '?')}"
                         f"（{'GPU' if d['env'].get('cuda_available') else 'CPU'}）上算，真實 mAP 在 {de.get('torch', '?')}"
                         f"（{'GPU' if de.get('cuda_available') else 'CPU'}）上算，兩者不是同一個環境。"
                         if d["env"].get("cuda_available") != de.get("cuda_available") else ""))
    return notes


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
                       f"{'（含 0）' if ci_has0 else ''} | {fmt_p(c['p_value'])} | "
                       f"{('✅（未達顯著）' if ci_has0 else '✅') if ok else '⚠️ 相反'}（預期{'正' if meta['expect'] > 0 else '負'}） | "
                       f"{strength(c['rho']) if ok else '—（方向相反，不評強度）'} |")
    out += ["", "對 mAP@0.5（次要）的 ρ：" + "；".join(
        f"{m} {corr['all']['map50'][m]['rho']:+.3f}" for m in METRICS if m in corr.get("all", {}).get("map50", {})), ""]

    out += sensitivity_section(rows)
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
            "只是退化方式不同。所以 24 個點不是 24 個獨立場域。p 值與 bootstrap CI（對資料點做 i.i.d. 重抽）**都假設點獨立，兩者都偏樂觀**，"
            "CI 只是比 p 值保守一些。共 9 個檢定（3 集合 × 3 指標，另有 mAP@0.5 一組），未做多重比較校正。",
            "- **用途是排序，不是預測精確 mAP**：ρ 衡量「排序一致性」，就算 ρ 高，也只能說「指標差的場域通常比較差」，"
            "不能用它換算出一個 mAP 數字。",
            *data_notes(d),
            "- **要真的上線用**，需要拿實際場域（不同桿位、路段、時段）的少量標註資料重新驗證門檻。", "",
            "---", "",
            f"**來源**：`{src_json.name}`（指標）＋ `{Path(d['eval_json']).name}`、`{Path(d['deg_json']).name}`（真實 mAP）"
            f"　**指標計算的 commit**：`{env.get('git_hash', 'unknown')}`（本報告的說明文字可能由之後的 commit 以 `--from-json` 重新產生，數字不變）　**ultralytics**：{env.get('ultralytics', 'n/a')}", "",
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
    bad = collapsed(rows)
    corr_kept = compute_correlations([r for r in rows if r not in bad]) if bad else {}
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
        for r in bad:   # 崩壞條件標出來：ρ 有一部分是靠它們撐起來的
            if r.get(m) is not None:
                ax.annotate(f"{split_label(r['split']).replace('擾動：', '')}（崩壞）", (r[m], r["map50_95"]),
                            textcoords="offset points", xytext=(-6, 8), ha="right", fontsize=9, color=PALETTE["text"])
        c = d["corr"]["all"]["map50_95"].get(m)
        if c:
            t = f"{METRICS[m]['label']}\n全部 ρ={c['rho']:+.2f} [{c['ci95'][0]:+.2f}, {c['ci95'][1]:+.2f}] n={c['n']}"
            ck = corr_kept["all"]["map50_95"].get(m) if bad else None
            if ck:
                t += f"\n剔除崩壞 ρ={ck['rho']:+.2f} [{ck['ci95'][0]:+.2f}, {ck['ci95'][1]:+.2f}] n={ck['n']}"
            ax.set_title(t, fontsize=11)
        ax.set_xlabel(m, fontsize=12)
        ax.set_ylabel("實際 mAP@0.5:0.95", fontsize=12)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
    axes[0].legend(fontsize=10, loc="lower right")
    fig.suptitle(f"表⑤ 場域風險預檢 — {d['exp']}（無標註指標 vs 實際 mAP@0.5:0.95）", fontsize=14)
    fig.text(0.01, 0.01, f"來源: site_risk.json  commit: {d['env'].get('git_hash', 'unknown')}", fontsize=9)
    fig.tight_layout(rect=(0, 0.03, 1, 0.90))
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
