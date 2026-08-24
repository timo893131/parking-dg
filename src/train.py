"""訓練進入點。所有超參來自 yaml config，CLI 只負責選 config 與覆寫路徑。

用法：
    python -m src.train --config configs/exp_baseline.yaml --smoke
    python -m src.train --config configs/exp_baseline.yaml --ds workspace/ds
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import yaml

from src.utils import REPO_ROOT, load_config, pick_device, set_seed, write_meta


def write_data_yaml(ds_root: Path, train_split: str, val_split: str, out: Path) -> Path:
    """產生 ultralytics 用的 data yaml。路徑相對於 ds_root。"""
    out.parent.mkdir(parents=True, exist_ok=True)
    spec = {
        "path": str(ds_root.resolve()),
        "train": f"images/{train_split}",
        "val": f"images/{val_split}",
        "names": {0: "plate"},
    }
    out.write_text(yaml.safe_dump(spec, sort_keys=False), encoding="utf-8")
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description="訓練 YOLO 車牌偵測器")
    ap.add_argument("--config", required=True)
    ap.add_argument("--ds", default=None, help="資料集根目錄，覆寫 config 的 ds_root")
    ap.add_argument("--smoke", action="store_true", help="煙霧測試：極小規模，只驗證管線")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--device", default=None)
    args = ap.parse_args()

    cfg = load_config(args.config)
    if args.ds:
        cfg["ds_root"] = args.ds

    if args.smoke:
        cfg.update(cfg.get("smoke", {}))
        cfg["name"] = "smoke"

    ds_root = Path(cfg["ds_root"])
    if not (ds_root / "images").is_dir():
        raise SystemExit(
            f"找不到 {ds_root}/images。\n"
            f"本機請先跑：make synth\n"
            f"Kaggle 請先跑：python -m src.data.ccpd_to_yolo --data-root /kaggle/input/..."
        )

    set_seed(cfg["seed"])
    device = pick_device(args.device or cfg.get("device"))

    run_dir = REPO_ROOT / "runs" / cfg["name"]
    data_yaml = write_data_yaml(
        ds_root, cfg["train_split"], cfg["val_split"], run_dir / "data.yaml"
    )

    from ultralytics import YOLO  # 延後 import，讓 --help 不必載入 torch

    model = YOLO(cfg["model"])

    print(f"[train] name={cfg['name']} device={device} imgsz={cfg['imgsz']} "
          f"epochs={cfg['epochs']} ds={ds_root}")
    t0 = time.time()
    model.train(
        data=str(data_yaml),
        epochs=cfg["epochs"],
        imgsz=cfg["imgsz"],
        batch=cfg["batch"],
        workers=cfg["workers"],
        seed=cfg["seed"],
        patience=cfg["patience"],      # 不早停：兩組實驗必須跑滿相同 epochs
        device=device,
        project=str(REPO_ROOT / "runs"),
        name=cfg["name"],
        exist_ok=True,
        resume=args.resume,
        deterministic=True,
        plots=True,
        val=True,
    )
    elapsed = round(time.time() - t0, 1)

    write_meta(run_dir, cfg, {"device": device, "elapsed_sec": elapsed, "smoke": args.smoke})
    print(f"\n[train] 完成，耗時 {elapsed}s。權重在 {run_dir / 'weights' / 'best.pt'}")


if __name__ == "__main__":
    main()
