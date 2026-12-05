"""把一次雲端執行的所有產出打包成單一 zip，讓你下載回本機後解壓到 repo 根目錄即可 commit。

收錄（路徑在 zip 內維持 repo 相對路徑，解壓即歸位）：
    results/**                      所有 json / csv / 圖
    reports/**                      所有表格 markdown
    runs/<exp>/weights/best.pt      每個實驗的最佳權重（YOLO11n 約 5.4MB）
    runs/<exp>/meta.json            config 快照 + git hash + 環境
    runs/<exp>/results.csv          ultralytics 每個 epoch 的訓練曲線（可追溯 epoch 是否跑滿）
    runs/<exp>/args.yaml            ultralytics 實際使用的完整超參
    manifest.json（若給 --ds）      本次實際使用的資料切分

刻意不收：last.pt（含 optimizer，比 best.pt 大一倍，續訓才需要，留在 Drive 即可）、
任何影像資料、任何 token / kaggle.json。

用法：
    python -m src.pack_results --runs-dir /content/drive/MyDrive/parking-dg/runs \
        --ds /content/ds --out /content/drive/MyDrive/parking-dg/parking_dg_results.zip
"""
from __future__ import annotations

import argparse
import json
import time
import zipfile
from pathlib import Path

from src.utils import REPO_ROOT, git_hash

RUN_FILES = ("weights/best.pt", "meta.json", "results.csv", "args.yaml")
FORBIDDEN_NAMES = {"kaggle.json", ".env", "credentials.json"}


def collect(runs_dirs: list[Path], ds: Path | None) -> list[tuple[Path, str]]:
    items: list[tuple[Path, str]] = []
    for top in ("results", "reports"):
        d = REPO_ROOT / top
        if d.is_dir():
            items += [(p, str(p.relative_to(REPO_ROOT))) for p in sorted(d.rglob("*")) if p.is_file()]

    seen: set[str] = set()
    for runs in runs_dirs:
        if not runs.is_dir():
            continue
        for exp_dir in sorted(p for p in runs.iterdir() if p.is_dir()):
            for rel in RUN_FILES:
                f = exp_dir / rel
                arc = f"runs/{exp_dir.name}/{rel}"
                if f.is_file() and arc not in seen:
                    items.append((f, arc))
                    seen.add(arc)

    if ds is not None and (ds / "manifest.json").is_file():
        items.append((ds / "manifest.json", "results/ds_manifest_used.json"))

    bad = [arc for _, arc in items if Path(arc).name in FORBIDDEN_NAMES]
    if bad:
        raise SystemExit(f"拒絕打包疑似憑證檔：{bad}")
    return items


def main() -> None:
    ap = argparse.ArgumentParser(description="打包 results/reports/權重成單一 zip")
    ap.add_argument("--runs-dir", action="append", default=[],
                    help="可重複給多個；預設只收 <repo>/runs")
    ap.add_argument("--ds", default=None, help="資料集目錄，收它的 manifest.json")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    runs_dirs = [REPO_ROOT / "runs"] + [Path(p) for p in args.runs_dir]
    items = collect(runs_dirs, Path(args.ds) if args.ds else None)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(out, "w", compression=zipfile.ZIP_DEFLATED) as z:
        for src, arc in items:
            z.write(src, arc)
        z.writestr("PACK_INFO.json", json.dumps({
            "packed_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            "git_hash": git_hash(),
            "n_files": len(items),
            "files": [arc for _, arc in items],
        }, indent=2, ensure_ascii=False))

    size_mb = out.stat().st_size / 1e6
    print(f"[pack] {len(items)} 個檔案 -> {out}（{size_mb:.1f} MB）")
    exps = sorted({a.split("/")[1] for _, a in items if a.startswith("runs/") and a.endswith("best.pt")})
    print(f"[pack] 含權重的實驗：{exps}")


if __name__ == "__main__":
    main()
