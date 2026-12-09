"""README 開頭用的一張總覽圖：四格，數字全部直接讀 results/*.json，不手填。

用法：python tools/make_showcase_fig.py  →  results/figs/showcase.png
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
R = ROOT / "results"
OUT = R / "figs" / "showcase.png"

BLUE, ORANGE, GRAY, TEXT, TEXT2 = "#257de0", "#f47230", "#b4bcc6", "#191919", "#666666"
plt.rcParams["font.sans-serif"] = ["Noto Sans CJK TC", "Noto Sans CJK JP", "PingFang TC",
                                   "Heiti TC", "Microsoft JhengHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

SUBSET = {"test_base": "Base", "test_db": "DB 過亮/過暗", "test_fn": "FN 遠/近", "test_rotate": "Rotate",
          "test_tilt": "Tilt", "test_weather": "Weather", "test_blur": "Blur", "test_challenge": "Challenge"}


def load(p):
    return json.loads((R / p).read_text())


def rows_by_split(d):
    return {r["split"]: r for r in d["rows"]}


def style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(GRAY)
    ax.tick_params(colors=TEXT2, labelsize=10)
    ax.grid(axis="x", color="#eeeeee", linewidth=0.8)
    ax.set_axisbelow(True)


def panel_gap(ax):
    rows = rows_by_split(load("baseline_eval.json"))
    items = sorted(((SUBSET[k], rows[k]["map50"], rows[k]["map50_95"]) for k in SUBSET if k in rows),
                   key=lambda t: t[2])
    y = range(len(items))
    ax.barh(y, [t[2] for t in items], height=0.6, color=BLUE, label="mAP@0.5:0.95（主要指標）")
    ax.scatter([t[1] for t in items], y, marker="|", s=160, color=TEXT2, linewidths=2,
               label="mAP@0.5（已飽和）", zorder=3)
    for i, t in zip(y, items):
        ax.text(t[2] - 0.01, i, f"{t[2]:.3f}", va="center", ha="right", color="white", fontsize=9)
    ax.set_yticks(list(y), [t[0] for t in items])
    ax.set_xlim(0, 1.05)
    ax.legend(loc="upper left", bbox_to_anchor=(0, -0.08), ncol=2, fontsize=8.5, frameon=False)
    ax.set_title("① mAP@0.5 都在 0.95–0.995，換嚴格指標才看到落差", loc="left", fontsize=12, color=TEXT)


def panel_aug(ax):
    b = rows_by_split(load("table3/baseline.json"))
    s = rows_by_split(load("table3/physaug_strong.json"))
    keys = [("test_db", "DB（真實）"), ("test_blur", "Blur（真實）"),
            ("pert_rain_L3", "雨 L3（訓練沒看過）"), ("pert_sensor_noise_L3", "雜訊 L3（訓練沒看過）")]
    x = range(len(keys))
    w = 0.38
    bv = [b[k]["map50_95"] for k, _ in keys]
    sv = [s[k]["map50_95"] for k, _ in keys]
    ax.bar([i - w / 2 - 0.01 for i in x], bv, width=w, color=GRAY, label="baseline")
    ax.bar([i + w / 2 + 0.01 for i in x], sv, width=w, color=ORANGE, label="物理增強 strong")
    for i, (bb, ss) in enumerate(zip(bv, sv)):
        ax.text(i + w / 2 + 0.01, ss + 0.01, f"{ss - bb:+.3f}", ha="center", va="bottom",
                fontsize=9.5, color=TEXT)
    ax.set_xticks(list(x), [n for _, n in keys], fontsize=9.5)
    ax.set_ylabel("mAP@0.5:0.95", color=TEXT2)
    ax.set_ylim(0, max(sv) * 1.2)
    ax.grid(axis="y", color="#eeeeee", linewidth=0.8)
    ax.grid(axis="x", visible=False)
    ax.legend(loc="upper left", fontsize=8.5, frameon=False, ncol=2)
    ax.set_title("② 物理增強：DB、Blur、沒看過的雨／雜訊 L3 提升\n（FN、Weather 未改善；單一 seed）", loc="left", fontsize=12, color=TEXT)


def panel_edge(ax):
    e = load("edge/baseline_cuda_kaggle.json")["rows"]
    base = next(r for r in e if r["format"] == "PyTorch FP32")["p50_ms"]
    y = range(len(e))
    colors = [GRAY if r["format"] == "PyTorch FP32" else BLUE for r in e]
    ax.barh(y, [r["p50_ms"] for r in e], height=0.55, color=colors)
    for i, r in zip(y, e):
        sp = base / r["p50_ms"]
        acc = r["acc"]["val"]["map50_95"]
        ax.text(r["p50_ms"] + 0.15, i, f"{r['p50_ms']:.2f} ms　{sp:.2f}×　val mAP {acc:.3f}",
                va="center", fontsize=9.5, color=TEXT)
    ax.set_yticks(list(y), [r["format"] for r in e])
    ax.invert_yaxis()
    ax.set_xlim(0, base * 1.9)
    ax.set_xlabel("p50 延遲（ms，只計模型前向，越短越好）", color=TEXT2)
    drops = []
    for f in ("edge/baseline_cuda_kaggle.json", "edge/physaug_strong_cuda_kaggle.json"):
        rs = {r["format"]: r for r in load(f)["rows"]}
        drops.append(rs["PyTorch FP32"]["acc"]["test_db"]["map50_95"] - rs["TensorRT INT8"]["acc"]["test_db"]["map50_95"])
    ax.text(0.98, 0.02, f"但 TensorRT INT8 在最難的 DB 子集（前 500 張）掉 {min(drops):.3f}–{max(drops):.3f}（兩個模型），見表④",
            transform=ax.transAxes,
            ha="right", va="bottom", fontsize=8.5, color=TEXT2)
    ax.set_title("③ T4 部署：TensorRT FP16 約 4 倍快、精度幾乎不變（val 500 張）", loc="left", fontsize=12, color=TEXT)


def panel_risk(ax):
    d = load("site_risk.json")
    real = [r for r in d["rows"] if r["kind"] == "real"]
    pert = [r for r in d["rows"] if r["kind"] != "real"]
    ax.scatter([r["feat_fd"] for r in pert], [r["map50_95"] for r in pert], s=40, color=GRAY,
               edgecolors="white", linewidths=1.5, label="合成擾動（16 個）", zorder=2)
    ax.scatter([r["feat_fd"] for r in real], [r["map50_95"] for r in real], s=60, color=BLUE,
               edgecolors="white", linewidths=1.5, label="真實子集（8 個）", zorder=3)
    for r in real:
        if r["split"] in ("test_db", "test_base", "test_fn"):
            ax.annotate(SUBSET[r["split"]].split()[0], (r["feat_fd"], r["map50_95"]),
                        textcoords="offset points", xytext=(6, 4), fontsize=9, color=TEXT)
    worst = min(pert, key=lambda r: r["map50_95"])
    ax.annotate("低光 L3", (worst["feat_fd"], worst["map50_95"]), textcoords="offset points",
                xytext=(-8, 8), ha="right", fontsize=9, color=TEXT)
    c = d["corr"]
    ra, rr = c["all"]["map50_95"]["feat_fd"], c["real"]["map50_95"]["feat_fd"]
    ax.text(0.98, 0.97, f"Spearman ρ　全部 {ra['rho']:+.2f}　真實子集 {rr['rho']:+.2f}",
            transform=ax.transAxes, ha="right", va="top", fontsize=9.5, color=TEXT)
    ax.set_xlabel("feat_fd：特徵分佈離訓練集多遠（不需標註）", color=TEXT2)
    ax.set_ylabel("實際 mAP@0.5:0.95", color=TEXT2)
    ax.grid(axis="y", color="#eeeeee", linewidth=0.8)
    ax.legend(loc="lower left", fontsize=8.5, frameon=False)
    ax.set_title("④ 不用標註，也能先找出明顯失效的場域", loc="left", fontsize=12, color=TEXT)


def main():
    fig, axes = plt.subplots(2, 2, figsize=(15, 9.5))
    for ax in axes.flat:
        style(ax)
    panel_gap(axes[0, 0])
    panel_aug(axes[0, 1])
    panel_edge(axes[1, 0])
    panel_risk(axes[1, 1])
    fig.suptitle("YOLO11n 車牌偵測：跨場域強健性 × 邊緣部署 × 無標註風險預檢", fontsize=15,
                 color=TEXT, x=0.01, ha="left")
    fig.text(0.01, 0.005, "數字由本腳本直接讀 results/*.json 產生；單一 seed，細節與限制見各報告。",
             fontsize=8.5, color=TEXT2)
    fig.tight_layout(rect=(0, 0.02, 1, 0.96), h_pad=2.5, w_pad=3)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT, dpi=150, facecolor="white")
    print(OUT)


if __name__ == "__main__":
    main()
