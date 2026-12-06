"""表⑤：指標不讀標註、Fréchet 距離、相關性 CI、CLI 的分級規則。"""
from __future__ import annotations

import ast
from pathlib import Path

import numpy as np

from src import risk, risk_check

REPO = Path(__file__).resolve().parent.parent


def test_proxy_code_never_reads_labels():
    """表⑤ 的指標計算不得碰標註：risk.py / risk_check.py 裡除了「取真實 mAP 做驗證」的 load_truth 之外，
    不能出現 labels 路徑或 read_gt 之類的讀取。"""
    for f in ("risk.py", "risk_check.py"):
        tree = ast.parse((REPO / "src" / f).read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Constant) and isinstance(node.value, str):
                assert node.value != "labels", f"{f} 參照了 labels 目錄"
            if isinstance(node, ast.Name):
                assert node.id != "read_gt", f"{f} 讀了 GT"


def test_frechet_zero_for_identical_and_grows_with_shift():
    rng = np.random.default_rng(0)
    x = rng.normal(size=(200, 8))
    mu, s = risk.gaussian_stats(x)
    assert abs(risk.frechet(mu, s, mu, s)) < 1e-6
    mu2, s2 = risk.gaussian_stats(x + 1.0)
    assert risk.frechet(mu, s, mu2, s2) > 7.9          # 8 維各平移 1 → ||Δμ||² = 8
    few = rng.normal(size=(5, 8))                       # 樣本 < 維度：共變異數奇異也要能算
    assert np.isfinite(risk.frechet(*risk.gaussian_stats(few), mu, s))


def test_spearman_ci_contains_rho():
    x = np.arange(20)
    c = risk.spearman_with_ci(x, x + np.random.default_rng(0).normal(0, 3, 20))
    assert c["ci95"][0] <= c["rho"] <= c["ci95"][1] and c["n"] == 20


def _calib(rho_fd, ci_fd):
    rows = [{"split": "test_base", "kind": "real", "map50_95": 0.76, "conf_mean": 0.9, "conf_entropy": 0.1, "feat_fd": 0.1},
            {"split": "test_db", "kind": "real", "map50_95": 0.48, "conf_mean": 0.7, "conf_entropy": 0.3, "feat_fd": 2.0},
            {"split": "test_fn", "kind": "real", "map50_95": 0.53, "conf_mean": 0.75, "conf_entropy": 0.3, "feat_fd": 1.5},
            {"split": "test_weather", "kind": "real", "map50_95": 0.75, "conf_mean": 0.88, "conf_entropy": 0.1, "feat_fd": 0.3}]
    corr = {"all": {"map50_95": {
        "conf_mean": {"rho": 0.2, "ci95": [-0.3, 0.6], "p_value": 0.4, "n": 4},
        "conf_entropy": {"rho": 0.5, "ci95": [0.1, 0.8], "p_value": 0.1, "n": 4},     # 方向相反 → 不合格
        "feat_fd": {"rho": rho_fd, "ci95": ci_fd, "p_value": 0.01, "n": 4}}}}
    return {"rows": rows, "corr": corr}


def test_assess_levels_and_refusal():
    confs = np.full(40, 0.7)
    # 給一個人工的特徵分佈參考，讓 feat_fd 可算
    ref = {"mu": np.zeros(4), "sigma": np.eye(4)}
    feats = np.random.default_rng(0).normal(1.0, 1.0, (40, 4))
    res = risk_check.assess(confs, feats, _calib(-0.9, [-0.95, -0.6]), ref)
    assert res["primary"] == "feat_fd" and res["level"] in ("低", "中", "高")
    assert res["verdict"]["conf_entropy"]["why"] == "方向與預期相反"
    # 沒有任何指標合格 → 拒絕給等級
    res2 = risk_check.assess(confs, feats, _calib(-0.2, [-0.7, 0.3]), ref)
    assert res2["level"] is None and any("不給等級" in w for w in res2["warnings"])
    # 沒有校準資料 → 只給指標
    res3 = risk_check.assess(confs[:5], feats[:5], None, None)
    assert res3["level"] is None and len(res3["warnings"]) == 2
