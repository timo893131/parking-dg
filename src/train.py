"""訓練進入點。所有超參來自 yaml config，CLI 只負責選 config 與覆寫路徑。

用法：
    python -m src.train --config configs/exp_baseline.yaml --smoke
    python -m src.train --config configs/exp_baseline.yaml --ds workspace/ds
    # Colab：checkpoint 寫到 Google Drive，斷線後同一行加 --resume 自動接續
    python -m src.train --config configs/exp_baseline.yaml --ds /content/ds \
        --runs-dir /content/drive/MyDrive/parking-dg/runs --resume

--resume 的語意（修正舊版的 bug：舊版把 resume=True 丟給 YOLO('yolo11n.pt')，
ultralytics 會去 cwd 底下找「最新的」last.pt，可能接到別的實驗）：
    - <runs-dir>/<name>/meta.json 標記 completed → 已經訓練完，直接跳過
    - <runs-dir>/<name>/weights/last.pt 存在     → 從這個 last.pt 精確接續
    - 都不存在                                     → 從頭訓練
"""
from __future__ import annotations

import argparse
import json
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


def build_trainer(cfg: dict):
    """回傳自訂 trainer 類別，或 None（= ultralytics 預設，跟 baseline 完全相同）。
    表③ 的訓練期增強／前處理在這裡掛進去，見 src/augment.py。"""
    physaug, pre = cfg.get("physaug"), cfg.get("preprocess")
    if pre not in (None, "clahe"):
        raise SystemExit(f"未知的 preprocess: {pre}")
    if not physaug and not pre:
        return None
    from src.augment import make_trainer

    return make_trainer(physaug, pre == "clahe")


def main() -> None:
    ap = argparse.ArgumentParser(description="訓練 YOLO 車牌偵測器")
    ap.add_argument("--config", required=True)
    ap.add_argument("--ds", default=None, help="資料集根目錄，覆寫 config 的 ds_root")
    ap.add_argument("--smoke", action="store_true", help="煙霧測試：極小規模，只驗證管線")
    ap.add_argument("--resume", action="store_true",
                    help="若此實驗已有 last.pt 就接續；已完成就跳過（見檔頭說明）")
    ap.add_argument("--runs-dir", default=None,
                    help="checkpoint 輸出根目錄，預設 <repo>/runs。Colab 指到 Google Drive 以便斷線續跑")
    ap.add_argument("--device", default=None)
    ap.add_argument("--seed", type=int, default=None,
                    help="覆寫 config 的 seed（用於重複實驗），實驗名稱自動加 _s<seed>，meta.json 會記錄")
    args = ap.parse_args()

    cfg = load_config(args.config)

    if args.smoke:
        cfg.update(cfg.get("smoke", {}))
        cfg["name"] = "smoke" if cfg["name"] == "baseline" else f"smoke_{cfg['name']}"
    if args.seed is not None and args.seed != cfg["seed"]:
        cfg["seed"] = args.seed
        cfg["name"] = f"{cfg['name']}_s{args.seed}"
    if args.ds:   # 放在 smoke 之後：--smoke --ds X 時用 X，不被 smoke 的預設路徑蓋掉
        cfg["ds_root"] = args.ds

    ds_root = Path(cfg["ds_root"])
    if not (ds_root / "images").is_dir():
        raise SystemExit(
            f"找不到 {ds_root}/images。\n"
            f"本機請先跑：make synth\n"
            f"Kaggle 請先跑：python -m src.data.ccpd_to_yolo --data-root /kaggle/input/..."
        )

    set_seed(cfg["seed"])
    device = pick_device(args.device or cfg.get("device"))

    runs_dir = Path(args.runs_dir) if args.runs_dir else REPO_ROOT / "runs"
    run_dir = runs_dir / cfg["name"]
    last_pt = run_dir / "weights" / "last.pt"
    meta_p = run_dir / "meta.json"

    if args.resume and meta_p.exists():
        if json.loads(meta_p.read_text(encoding="utf-8")).get("completed"):
            print(f"[train] {cfg['name']} 已完成（{meta_p}），跳過。要重訓請先刪掉該目錄。")
            return

    data_yaml = write_data_yaml(
        ds_root, cfg["train_split"], cfg["val_split"], run_dir / "data.yaml"
    )

    from ultralytics import YOLO  # 延後 import，讓 --help 不必載入 torch

    resumed = bool(args.resume and last_pt.exists())
    train_kwargs = {}
    trainer_cls = build_trainer(cfg)
    if trainer_cls is not None:
        train_kwargs["trainer"] = trainer_cls

    print(f"[train] name={cfg['name']} device={device} imgsz={cfg['imgsz']} "
          f"epochs={cfg['epochs']} ds={ds_root} runs={runs_dir} resumed={resumed}")
    t0 = time.time()
    if resumed:
        # 從這個實驗自己的 last.pt 接續；超參、data、epochs 全部沿用 checkpoint 內存的 args
        YOLO(str(last_pt)).train(resume=True, **train_kwargs)
    else:
        YOLO(cfg["model"]).train(
            data=str(data_yaml),
            epochs=cfg["epochs"],
            imgsz=cfg["imgsz"],
            batch=cfg["batch"],
            workers=cfg["workers"],
            seed=cfg["seed"],
            patience=cfg["patience"],      # 不早停：兩組實驗必須跑滿相同 epochs
            device=device,
            project=str(runs_dir),
            name=cfg["name"],
            exist_ok=True,
            deterministic=True,
            plots=True,
            val=True,
            **train_kwargs,
        )
    elapsed = round(time.time() - t0, 1)

    write_meta(run_dir, cfg, {"device": device, "elapsed_sec": elapsed, "smoke": args.smoke,
                              "resumed": resumed, "completed": True})
    print(f"\n[train] 完成，耗時 {elapsed}s（本次 session）。權重在 {run_dir / 'weights' / 'best.pt'}")


if __name__ == "__main__":
    main()
