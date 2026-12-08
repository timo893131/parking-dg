"""表④ 邊緣部署成本：同一顆模型在不同 runtime / 精度下的大小、延遲、FPS 與量化後精度。

| 格式 | 在哪量 | 怎麼做 |
|---|---|---|
| PyTorch FP32 | CPU（本環境 + Kaggle/Colab）、T4 | ultralytics 模型 fuse 後直接 forward |
| ONNX Runtime FP32 | CPU | `yolo export format=onnx`（opset 預設、static 1×3×640×640） |
| ONNX Runtime INT8（靜態 QDQ） | CPU | onnxruntime `quantize_static`，per-channel，校正用 **train** 前 N 張（不是評估用的圖） |
| ONNX Runtime INT8（偵測頭保留 FP32） | CPU | 同上，但最後一層 Detect 頭（框回歸 DFL + 分類）不量化——YOLO 的框回歸對量化最敏感，這是常見的混合精度做法 |
| TensorRT FP16 / INT8 | Kaggle/Colab T4 | ultralytics `format=engine half/int8`，INT8 校正同樣用 train 子集 |

量測規則（edge-bench agent 硬性要求）：
- 延遲 = **模型前向**（固定 1×3×640×640 輸入，不含讀圖、letterbox、NMS），batch=1
- 暖機 20 次後量 200 次，報 p50 / p95 / 平均，FPS = 1000 / 平均延遲
- 精度：每種格式都用 ultralytics val 在**同一份**評估子集上跑（val 前 500 張 + 最難的真實子集 DB 前 500 張），
  一律用 640×640 方形 letterbox（rect=False），讓 PyTorch 與 static ONNX/TensorRT 的前處理完全相同
- 記錄 CPU 型號、執行緒數、套件版本到結果檔

用法：
    # 本環境 CPU（沒有 CCPD → 只量延遲與大小，mAP 寫「未測」）
    python -m src.edge_bench run --tag baseline --weights runs/baseline/weights/best.pt --device cpu --threads 4 1
    # Kaggle / Colab：CPU + T4，含 mAP 與 TensorRT
    python -m src.edge_bench run --tag baseline --weights runs/baseline/weights/best.pt --device cpu --ds /content/ds
    python -m src.edge_bench run --tag baseline --weights runs/baseline/weights/best.pt --device cuda --ds /content/ds --trt
    # 彙整（任何地方）
    python -m src.edge_bench render
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import shutil
import statistics
import time
from pathlib import Path

import numpy as np

from src.utils import REPO_ROOT, env_info

OUT_DIR = REPO_ROOT / "results" / "edge"
IMGSZ = 640
WARMUP, RUNS = 20, 200
MAP_SPLITS = {"val": "edge_val500", "test_db": "edge_db500"}   # 原 split -> 評估用子集名稱
N_MAP, N_CALIB = 500, 300


# --------------------------------------------------------------------------- #
# 環境
# --------------------------------------------------------------------------- #
def cpu_name() -> str:
    try:
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or platform.machine()


def bench_env(threads: int | None) -> dict:
    e = env_info()
    e.update({"cpu": cpu_name(), "cpu_count": os.cpu_count(), "threads": threads})
    try:
        import onnxruntime as ort

        e["onnxruntime"] = ort.__version__
    except ImportError:
        pass
    try:
        import tensorrt as trt

        e["tensorrt"] = trt.__version__
    except ImportError:
        pass
    return e


# --------------------------------------------------------------------------- #
# 計時
# --------------------------------------------------------------------------- #
def time_fn(fn, sync=None) -> dict:
    for _ in range(WARMUP):
        fn()
    if sync:
        sync()
    ts = []
    for _ in range(RUNS):
        t0 = time.perf_counter()
        fn()
        if sync:
            sync()
        ts.append((time.perf_counter() - t0) * 1000)
    ts.sort()
    mean = statistics.fmean(ts)
    return {"p50_ms": round(ts[len(ts) // 2], 3), "p95_ms": round(ts[int(len(ts) * 0.95) - 1], 3),
            "mean_ms": round(mean, 3), "fps": round(1000 / mean, 1), "warmup": WARMUP, "runs": RUNS}


def sample_input(ds_root: Path | None) -> np.ndarray:
    """1×3×640×640 float32。有資料集就用一張真實 val 圖（letterbox），否則固定亂數（前向延遲與內容無關）。"""
    if ds_root and (ds_root / "images" / "val").is_dir():
        import cv2
        from ultralytics.data.augment import LetterBox

        p = sorted((ds_root / "images" / "val").glob("*.jpg"))[0]
        im = LetterBox((IMGSZ, IMGSZ), auto=False)(image=cv2.imread(str(p)))
        x = im[..., ::-1].transpose(2, 0, 1)[None].astype(np.float32) / 255.0
        return np.ascontiguousarray(x)
    return np.random.default_rng(0).random((1, 3, IMGSZ, IMGSZ), dtype=np.float32)


def bench_torch(weights: Path, x: np.ndarray, device: str, threads: int | None) -> dict:
    import torch
    from ultralytics import YOLO

    if threads:
        torch.set_num_threads(threads)
    m = YOLO(str(weights)).model.fuse().eval().float().to(device)
    t = torch.from_numpy(x).to(device)
    sync = torch.cuda.synchronize if device.startswith("cuda") else None

    def fn():
        with torch.inference_mode():
            m(t)

    return time_fn(fn, sync)


def bench_ort(onnx_path: Path, x: np.ndarray, threads: int | None, provider: str = "CPUExecutionProvider") -> dict:
    import onnxruntime as ort

    so = ort.SessionOptions()
    if threads:
        so.intra_op_num_threads = threads
        so.inter_op_num_threads = 1
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    sess = ort.InferenceSession(str(onnx_path), so, providers=[provider])
    name = sess.get_inputs()[0].name
    return time_fn(lambda: sess.run(None, {name: x}))


def bench_trt(engine: Path, x: np.ndarray) -> dict:
    import torch
    from ultralytics.nn.autobackend import AutoBackend

    m = AutoBackend(str(engine), device=torch.device("cuda:0"))
    t = torch.from_numpy(x).cuda()
    if getattr(m, "fp16", False):
        t = t.half()
    return time_fn(lambda: m(t), torch.cuda.synchronize)


# --------------------------------------------------------------------------- #
# 匯出與量化
# --------------------------------------------------------------------------- #
def export_onnx(weights: Path, out_dir: Path) -> Path:
    from ultralytics import YOLO

    dst = out_dir / f"{weights.stem}_fp32.onnx"
    if dst.exists():
        return dst
    p = Path(YOLO(str(weights)).export(format="onnx", imgsz=IMGSZ, dynamic=False, simplify=True, batch=1))
    shutil.move(str(p), dst)
    return dst


def calib_images(ds_root: Path | None, n: int) -> list[np.ndarray]:
    """INT8 校正影像：train split 前 n 張（排序後、可重現）。刻意不用 val / test，評估影像不參與校正。"""
    import cv2
    from ultralytics.data.augment import LetterBox

    lb = LetterBox((IMGSZ, IMGSZ), auto=False)
    if ds_root and (ds_root / "images" / "train").is_dir():
        paths = sorted((ds_root / "images" / "train").glob("*.jpg"))[:n]
        return [lb(image=cv2.imread(str(p))) for p in paths]
    return []


def head_node_names(onnx_path: Path, weights: Path) -> list[str]:
    """最後一層（Detect 頭）的節點名稱。ultralytics 匯出的節點以 /model.<層號>/ 開頭。"""
    import onnx
    from ultralytics import YOLO

    head_idx = len(YOLO(str(weights)).model.model) - 1
    g = onnx.load(str(onnx_path)).graph
    prefix = f"/model.{head_idx}/"
    return [n.name for n in g.node if n.name.startswith(prefix)]


def quantize_int8(fp32: Path, weights: Path, images: list[np.ndarray], out_dir: Path, keep_head: bool) -> Path:
    from onnxruntime.quantization import CalibrationDataReader, QuantFormat, QuantType, quantize_static
    from onnxruntime.quantization.shape_inference import quant_pre_process

    tag = "int8_headfp32" if keep_head else "int8"
    dst = out_dir / f"{weights.stem}_{tag}.onnx"
    if dst.exists():
        return dst
    pre = out_dir / f"{weights.stem}_fp32_pre.onnx"
    if not pre.exists():
        quant_pre_process(str(fp32), str(pre), skip_symbolic_shape=True)

    import onnxruntime as ort

    in_name = ort.InferenceSession(str(fp32), providers=["CPUExecutionProvider"]).get_inputs()[0].name

    class Reader(CalibrationDataReader):
        def __init__(self):
            self.it = iter(images)

        def get_next(self):
            im = next(self.it, None)
            if im is None:
                return None
            x = im[..., ::-1].transpose(2, 0, 1)[None].astype(np.float32) / 255.0
            return {in_name: np.ascontiguousarray(x)}

    exclude = head_node_names(fp32, weights) if keep_head else []
    quantize_static(str(pre), str(dst), Reader(), quant_format=QuantFormat.QDQ, per_channel=True,
                    activation_type=QuantType.QUInt8, weight_type=QuantType.QInt8,
                    nodes_to_exclude=exclude)
    return dst


def export_trt(weights: Path, out_dir: Path, ds_root: Path, int8: bool) -> Path:
    from ultralytics import YOLO

    tag = "trt_int8" if int8 else "trt_fp16"
    dst = out_dir / f"{weights.stem}_{tag}.engine"
    if dst.exists():
        return dst
    kw = {"half": True}
    if int8:
        # 校正資料：yaml 的 val 指向 train 子集（edge_calib），不碰評估用影像
        calib_yaml = out_dir / "calib.yaml"
        calib_yaml.write_text(f"path: {ds_root.resolve()}\ntrain: images/edge_calib\nval: images/edge_calib\n"
                              f"names: {{0: plate}}\n", encoding="utf-8")
        kw = {"int8": True, "data": str(calib_yaml), "fraction": 1.0}
    p = Path(YOLO(str(weights)).export(format="engine", imgsz=IMGSZ, batch=1, dynamic=False, device=0, **kw))
    shutil.move(str(p), dst)
    return dst


# --------------------------------------------------------------------------- #
# 精度
# --------------------------------------------------------------------------- #
def materialize_subset(ds_root: Path, src_split: str, name: str, n: int) -> str:
    d_img, d_lbl = ds_root / "images" / name, ds_root / "labels" / name
    if d_img.is_dir():
        return name
    d_img.mkdir(parents=True)
    d_lbl.mkdir(parents=True)
    for p in sorted((ds_root / "images" / src_split).glob("*.jpg"))[:n]:
        shutil.copy2(p.resolve(), d_img / p.name)
        lbl = ds_root / "labels" / src_split / f"{p.stem}.txt"
        if lbl.exists():
            shutil.copy2(lbl, d_lbl / lbl.name)
    return name


def eval_map(model_path: Path, ds_root: Path, split: str, device: str, preprocess: str | None) -> dict:
    import yaml
    from ultralytics import YOLO

    from src.augment import make_validator

    y = OUT_DIR / "_yaml" / f"{split}.yaml"
    y.parent.mkdir(parents=True, exist_ok=True)
    y.write_text(yaml.safe_dump({"path": str(ds_root.resolve()), "train": f"images/{split}",
                                 "val": f"images/{split}", "names": {0: "plate"}}), encoding="utf-8")
    r = YOLO(str(model_path), task="detect").val(
        data=str(y), imgsz=IMGSZ, batch=1, rect=False, device=device, split="val", verbose=False, plots=False,
        validator=make_validator(preprocess == "clahe"), project=str(OUT_DIR / "_val"), name="v", exist_ok=True)
    return {"map50": round(float(r.box.map50), 5), "map50_95": round(float(r.box.map), 5)}


def clahe_latency(x: np.ndarray) -> dict:
    from src.augment import clahe

    im = np.ascontiguousarray((x[0].transpose(1, 2, 0)[..., ::-1] * 255).astype(np.uint8))
    return time_fn(lambda: clahe(im))


# --------------------------------------------------------------------------- #
# run
# --------------------------------------------------------------------------- #
def cmd_run(args) -> None:
    weights = Path(args.weights)
    ds_root = Path(args.ds) if args.ds else None
    work = Path(args.work) / args.tag
    work.mkdir(parents=True, exist_ok=True)
    meta_p = weights.parent.parent / "meta.json"
    preprocess = args.preprocess
    if preprocess is None and meta_p.exists():
        preprocess = (json.loads(meta_p.read_text(encoding="utf-8")).get("config") or {}).get("preprocess")

    x = sample_input(ds_root)
    have_data = ds_root is not None and (ds_root / "images" / "val").is_dir()
    map_splits = {}
    if have_data:
        for src, name in MAP_SPLITS.items():
            if (ds_root / "images" / src).is_dir():
                map_splits[src] = materialize_subset(ds_root, src, name, N_MAP)
        materialize_subset(ds_root, "train", "edge_calib", N_CALIB)

    def acc(path: Path, dev: str) -> dict:
        if not have_data or args.no_map:
            return {}
        return {src: eval_map(path, ds_root, name, dev, preprocess) for src, name in map_splits.items()}

    rows = []
    fp32 = export_onnx(weights, work)
    if args.device == "cpu":
        calib = calib_images(ds_root, N_CALIB)
        int8_note = "校正：train 前 300 張"
        if not calib:
            # 沒有真實資料（本環境）：只為了量延遲而用 val 等價的固定亂數影像校正。量化後的圖結構相同，
            # 延遲有代表性，但這顆 INT8 模型的精度沒有意義，所以 mAP 一律不量。
            rng = np.random.default_rng(0)
            calib = [rng.integers(0, 255, (IMGSZ, IMGSZ, 3), dtype=np.uint8) for _ in range(8)]
            int8_note = "校正：亂數影像（僅供量延遲，精度無意義、不量 mAP）"
        int8 = quantize_int8(fp32, weights, calib, work, keep_head=False)
        int8h = quantize_int8(fp32, weights, calib, work, keep_head=True)
        for th in args.threads:
            for fmt, path, fn in (
                ("PyTorch FP32", weights, lambda th=th: bench_torch(weights, x, "cpu", th)),
                ("ONNX Runtime FP32", fp32, lambda th=th: bench_ort(fp32, x, th)),
                ("ONNX Runtime INT8（靜態 QDQ）", int8, lambda th=th: bench_ort(int8, x, th)),
                ("ONNX Runtime INT8（偵測頭 FP32）", int8h, lambda th=th: bench_ort(int8h, x, th)),
            ):
                t = fn()
                rows.append({"format": fmt, "device": "cpu", "threads": th, "file": path.name,
                             "size_mb": round(path.stat().st_size / 1e6, 2), **t,
                             "note": int8_note if "INT8" in fmt else
                             ("ultralytics 的 .pt 以 FP16 儲存權重，載入後以 FP32 推論" if fmt == "PyTorch FP32" else "")})
                print(f"  [{th} threads] {fmt:32s} p50={t['p50_ms']:.2f}ms p95={t['p95_ms']:.2f}ms fps={t['fps']}")
        if have_data and not args.no_map and calib is not None and "亂數" not in int8_note:
            for r in rows:
                if r["threads"] == args.threads[0]:
                    r["acc"] = acc(work / r["file"] if r["file"] != weights.name else weights, "cpu")
        if preprocess == "clahe":
            c = clahe_latency(x)
            rows.append({"format": "CLAHE 前處理（每張，cv2）", "device": "cpu", "threads": None, "file": "",
                         "size_mb": None, **c, "note": "此模型推論前必須額外執行"})
    else:
        rows.append({"format": "PyTorch FP32", "device": "cuda", "threads": None, "file": weights.name,
                     "size_mb": round(weights.stat().st_size / 1e6, 2), **bench_torch(weights, x, "cuda:0", None),
                     "acc": acc(weights, "0"), "note": ""})
        if args.trt:
            for int8 in (False, True):
                eng = export_trt(weights, work, ds_root, int8)
                rows.append({"format": "TensorRT INT8" if int8 else "TensorRT FP16", "device": "cuda",
                             "threads": None, "file": eng.name, "size_mb": round(eng.stat().st_size / 1e6, 2),
                             **bench_trt(eng, x), "acc": acc(eng, "0"),
                             "note": "校正：train 前 300 張" if int8 else ""})
        for r in rows:
            print(f"  {r['format']:20s} p50={r['p50_ms']:.2f}ms p95={r['p95_ms']:.2f}ms fps={r['fps']} acc={r.get('acc')}")

    out = Path(args.out) / f"{args.tag}_{args.device}{args.suffix}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"tag": args.tag, "weights": str(weights), "preprocess": preprocess,
                               "device": args.device, "env": bench_env(args.threads[0] if args.device == "cpu" else None),
                               "map_subsets": {k: f"{k} 前 {N_MAP} 張" for k in map_splits},
                               "imgsz": IMGSZ, "rows": rows}, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[edge] 寫入 {out}")


# --------------------------------------------------------------------------- #
# render
# --------------------------------------------------------------------------- #
COLLAPSE_FRAC = 0.5   # 量化後 mAP@0.5:0.95 低於 FP32 的一半＝精度崩壞，不能部署，加速倍數不列


def collapsed_row(r: dict, ref_acc: dict) -> bool:
    a = r.get("acc") or {}
    return any(k in a and k in ref_acc and a[k]["map50_95"] < COLLAPSE_FRAC * ref_acc[k]["map50_95"]
               for k in ("val", "test_db"))


def notes_section(bad_rows, ort_versions, trt_int8_db) -> list[str]:
    out = []
    if bad_rows:
        out += ["## ❌ 精度崩壞的格式（不可部署）", "",
                "以下格式量化後 mAP@0.5:0.95 低於 FP32 的一半（這條規則是看到結果後才加的，用來標示，不用來挑結果），延遲再快也沒有意義，表中加速倍數改列「—」：", ""]
        out += [f"- {t}（{'GPU' if dev == 'cuda' else 'CPU'}）：{fmt}" for t, dev, fmt in bad_rows]
        out += ["", "結果檔沒有記錄偵測框數等診斷資訊，**崩壞原因未調查**；同表「偵測頭保留 FP32」的混合精度版本精度正常，"
                "只能說明問題跟偵測頭被量化有關聯，不能當作已確認的原因。", ""]
    vs = {v for v in ort_versions.values() if v}
    if len(vs) > 1:
        out += ["## 套件版本差異", "",
                "不同模型的 CPU 結果檔是在不同批次量的，onnxruntime 版本不同（"
                + "、".join(f"{t}：{v}" for t, v in ort_versions.items()) + "），"
                "所以不同模型之間的 ONNX Runtime 延遲不是在同一個 runtime 版本下量的，跨模型比較 ONNX 延遲時請保留這個差異。", ""]
    if trt_int8_db:
        out += ["## TensorRT INT8 在最難子集掉得比較多", ""]
        out += [f"- {t}：val Δ {dv:+.4f}，DB Δ {dd:+.4f}" for t, dv, dd in trt_int8_db]
        out += ["", "INT8 校正只用 train 前 300 張；在過亮／過暗的 DB 子集上掉分明顯大於 val，一個可能的解釋是校正資料沒有涵蓋極端曝光（未驗證）。"
                "部署 INT8 前應該用涵蓋目標場域光照條件的校正集，並在最難的條件上驗證精度。", ""]
    return out


def cmd_render(args) -> None:
    files = sorted(Path(args.results).glob("*.json"))
    rep = Path(args.report)
    lines = ["# 表④ 邊緣部署成本", "",
             "延遲 = 模型前向（1×3×640×640，batch=1，不含讀圖／letterbox／NMS），暖機 20 次後量 200 次。"
             "FPS = 1000 / 平均延遲。加速倍數 = 同裝置、同執行緒數的 PyTorch FP32 p50 ÷ 該格式 p50。",
             "精度欄：ultralytics val、640×640 方形 letterbox（rect=False）、batch=1，評估子集為 val 前 500 張與"
             "最難的真實子集 DB 前 500 張。INT8 校正用 train 前 300 張，**不含任何評估影像**。", ""]
    if not files:
        lines += ["**未測。** `results/edge/` 沒有結果檔。"]
        rep.write_text("\n".join(lines) + "\n", encoding="utf-8")
        return
    bad_rows, ort_versions, trt_int8_db = [], {}, []
    known_bad = set()
    for f in files:
        d0 = json.loads(f.read_text(encoding="utf-8"))
        r0 = next((r for r in d0["rows"] if r["format"] == "PyTorch FP32"), None)
        for r in d0["rows"]:
            if r0 and collapsed_row(r, r0.get("acc") or {}):
                known_bad.add((d0["tag"], r["format"]))
    for f in files:
        d = json.loads(f.read_text(encoding="utf-8"))
        if d["device"] == "cpu" and any(r.get("acc") for r in d["rows"]):
            ort_versions[d["tag"]] = d["env"].get("onnxruntime")
        _ref = next((r for r in d["rows"] if r["format"] == "PyTorch FP32"), None)
        for r in d["rows"]:
            if r["format"] == "TensorRT INT8" and _ref and "test_db" in (r.get("acc") or {}) and "test_db" in (_ref.get("acc") or {}):
                trt_int8_db.append((d["tag"], r["acc"]["val"]["map50_95"] - _ref["acc"]["val"]["map50_95"],
                                    r["acc"]["test_db"]["map50_95"] - _ref["acc"]["test_db"]["map50_95"]))
        e = d["env"]
        hw = f"{e.get('gpu')}" if d["device"] == "cuda" else f"{e.get('cpu')}（{e.get('cpu_count')} 核）"
        lines += [f"## {d['tag']} — {'GPU' if d['device'] == 'cuda' else 'CPU'}：{hw}", "",
                  f"來源：`{f.name}`｜commit `{e.get('git_hash')}`｜torch {e.get('torch')}｜"
                  f"onnxruntime {e.get('onnxruntime', '—')}｜TensorRT {e.get('tensorrt', '—')}｜"
                  f"ultralytics {e.get('ultralytics')}" + (f"｜前處理：{d['preprocess']}" if d.get("preprocess") else ""),
                  "",
                  "| 格式 | 執行緒 | 大小 MB | p50 ms | p95 ms | FPS | 加速 | val mAP@0.5:0.95 | Δ | DB mAP@0.5:0.95 | Δ | val mAP@0.5 | 備註 |",
                  "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|"]
        ref = {}
        for r in d["rows"]:
            if r["format"] == "PyTorch FP32":
                ref[r["threads"]] = r
        for r in d["rows"]:
            base = ref.get(r["threads"])
            sp = f"{base['p50_ms'] / r['p50_ms']:.2f}×" if base and r.get("size_mb") is not None else "—"
            a, ba = r.get("acc") or {}, ((ref.get(d["rows"][0]["threads"]) or {}).get("acc") or {})

            def cell(split, key="map50_95"):
                return f"{a[split][key]:.4f}" if split in a else "未測"

            def dl(split):
                if split in a and split in ba and r["format"] != "PyTorch FP32":
                    return f"{a[split]['map50_95'] - ba[split]['map50_95']:+.4f}"
                return "—"

            size = f"{r['size_mb']:.2f}" if r.get("size_mb") is not None else "—"
            note = r.get("note", "")
            if collapsed_row(r, ba):
                sp = "—（精度崩壞）"
                bad_rows.append((d["tag"], d["device"], r["format"]))
            elif not a and (d["tag"], r["format"]) in known_bad:
                sp = f"（{sp}，但精度崩壞）"
                note = (note + "；" if note else "") + "本檔沒量精度；同一格式在有量精度的結果檔中 mAP 崩壞，不可部署"
            lines.append(f"| {r['format']} | {r['threads'] or '—'} | {size} | {r['p50_ms']:.2f} | {r['p95_ms']:.2f} | "
                         f"{r['fps']} | {sp} | {cell('val')} | {dl('val')} | {cell('test_db')} | {dl('test_db')} | "
                         f"{cell('val', 'map50')} | {note} |")
        lines.append("")
    lines += notes_section(bad_rows, ort_versions, trt_int8_db)
    tags = sorted({json.loads(f.read_text(encoding="utf-8"))["tag"] for f in files})
    lines += ["## 量測範圍與雜訊", "",
              f"本表只量了這些模型：{'、'.join(tags)}（表③ 其他設定沒有量）。每個數字是單次執行（暖機 20、量 200 次）的結果；"
              "同一架構、不同權重的兩個模型在同一格式下的延遲差異，可以拿來估計量測雜訊的大小。"
              "INT8 與 FP16 在 T4 上的快慢差距若小於這個雜訊，就不能說哪一個比較快。", ""]
    lines += ["---", "",
              "**怎麼讀**：「未測」代表該環境沒有那一欄的條件（例如本環境沒有 CCPD，所以只量延遲與大小；"
              "精度由 Kaggle/Colab 上同一套程式量測）。T4 與雲端 CPU 都不是停車柱上實際的 SoC，"
              "這張表比的是**不同 runtime／精度之間的相對成本與精度代價**，不是絕對值。",
              "", "所有數字由 `src/edge_bench.py` 直接量測寫入，未經人工調整。"]
    rep.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"[edge] 寫入 {rep}")


def main() -> None:
    ap = argparse.ArgumentParser(description="表④ 邊緣部署成本")
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--tag", required=True, help="模型代號，例如 baseline / physaug")
    r.add_argument("--weights", required=True)
    r.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    r.add_argument("--threads", type=int, nargs="+", default=[os.cpu_count() or 1],
                   help="CPU 執行緒數，可給多個（例 4 1）；精度只在第一個執行緒數下量一次")
    r.add_argument("--ds", default=None, help="資料集根目錄；不給就只量延遲與大小")
    r.add_argument("--preprocess", default=None, choices=[None, "clahe"])
    r.add_argument("--trt", action="store_true", help="cuda 時一併匯出並量測 TensorRT FP16/INT8")
    r.add_argument("--no-map", action="store_true")
    r.add_argument("--work", default=str(REPO_ROOT / "runs" / "_edge"))
    r.add_argument("--out", default=str(OUT_DIR))
    r.add_argument("--suffix", default="", help="結果檔名後綴，例如 _local / _colab，區分不同機器")
    g = sub.add_parser("render")
    g.add_argument("--results", default=str(OUT_DIR))
    g.add_argument("--report", default=str(REPO_ROOT / "reports" / "table4_edge.md"))
    args = ap.parse_args()
    cmd_run(args) if args.cmd == "run" else cmd_render(args)


if __name__ == "__main__":
    main()
