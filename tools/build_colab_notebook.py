"""產生 notebooks/colab_runner.ipynb。

notebook 本身不手寫 JSON，由這支腳本產生，原因：
  1. 每個 cell 的內容在這裡是一般 Python 字串，diff 可讀、code review 看得懂
  2. tests/test_colab_notebook.py 會用 PDG_LOCAL_TEST=1 實際執行產生出來的 notebook
     （合成資料、CPU、不掛 Drive、不 clone），確認每一格真的能跑，而不是只長得像能跑

改 notebook 一律改這支腳本，然後：
    python tools/build_colab_notebook.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import nbformat as nbf

OUT = Path(__file__).resolve().parent.parent / "notebooks" / "colab_runner.ipynb"

MD_HEADER = r"""# parking-dg · Colab 執行器

這個 notebook **只做 clone + 執行 + 打包**，所有邏輯都在 repo 的 `src/` 裡。

## 開始前你要準備的東西

| 項目 | 必要？ | 怎麼準備 |
|---|---|---|
| **Colab GPU（T4）** | 必要 | 選單「執行階段 → 變更執行階段類型 → T4 GPU」 |
| **GitHub token** | 必要（repo 是 private） | GitHub → Settings → Developer settings → Fine-grained tokens，只勾這個 repo、`Contents: Read-only`。Cell 2 會用輸入框問你，**不會寫進 notebook、不會寫進 repo 的 git 設定** |
| **Google Drive 授權** | 必要 | Cell 1 會跳授權視窗。checkpoint 與結果存 Drive，斷線可續跑。約需 0.5 GB 空間 |
| `kaggle.json` | 選用 | 只有 `DATA_SOURCE = "kaggle"` 才需要。預設用 Hugging Face 鏡像（不需任何帳號）。Cell 4 會跳上傳框，檔案只放在 `~/.kaggle/`，不進 repo |

## 每格大約多久（T4，免費版 Colab）

| Cell | 做什麼 | 時間 | 斷線後 |
|---|---|---|---|
| 0 | 設定（分支、資料來源） | 即時 | 重跑 |
| 1 | GPU 檢查 + 掛 Drive | < 1 分鐘 | 重跑 |
| 2 | clone repo（輸入 token） | < 1 分鐘 | 重跑 |
| 3 | 安裝套件（ultralytics 鎖 8.4.127） | 1–2 分鐘 | 重跑 |
| 4 | 下載 CCPD 到 Colab 本機磁碟並解壓 | **20–35 分鐘** | 本機磁碟會清空，要重跑 |
| 5 | 依 `results/ccpd_manifest.json` 逐檔重建同一份切分 + 健檢 | 2–4 分鐘 | 重跑 |
| 6 | 平台重現性檢查：同一顆 baseline 權重在 Colab 重跑表① | 5–10 分鐘 | 已完成會自動跳過 |
| 7 | 重跑表②（含 L0 實測） | 10–20 分鐘 | 已完成會自動跳過 |
| 8 | **表③ 訓練** 3 個設定（YOLO11n、30 epochs，規格同 baseline） | **每個 2–3 小時，共 6–9 小時** | 從 Drive 上的 `last.pt` 接續；已完成的設定跳過。可以分好幾天、好幾個 session 跑 |
| 9 | 表③ 評估：baseline + 各設定 × 8 真實子集 + 16 擾動，產報告 | 每個模型 10–15 分鐘 | 已評估的模型跳過 |
| 10 | （選用）最佳設定再跑 seed=1，確認不是偶然 | 2–3 小時 + 15 分鐘 | 同 Cell 8 |
| 11 | 失敗案例分析（baseline vs 最佳設定，DB/FN/Blur） | 5–10 分鐘 | 重跑 |
| 12 | **表④ 部署成本**：baseline 與表③ 最佳模型 × (Colab CPU：PyTorch／ONNX FP32／ONNX INT8；T4：PyTorch／TensorRT FP16／INT8)，含量化後 mAP | 每個模型 25–40 分鐘（TensorRT 匯出與 INT8 校正最久） | 已完成的模型跳過 |
| 13 | **表⑤ 場域風險預檢**：baseline 在 8 真實子集 + 16 擾動條件上算無標註指標，與實際 mAP 做 Spearman + bootstrap CI；示範 CLI | 15–25 分鐘 | 重跑 |
| 99 | 打包 zip（存 Drive + 下載） | < 1 分鐘 | 重跑 |

**斷線怎麼辦**：從 Cell 0 依序重跑即可。已完成的步驟會偵測到 Drive 上的結果而跳過；
訓練會從 Drive 上的 `last.pt` 接續。CCPD 必須重新下載（Colab 本機磁碟不保留），
這是刻意的：**訓練資料不從 Google Drive 讀**（二十幾萬張小檔在 Drive FUSE 上會 IO 卡死）。

**最後要傳回來的東西**：Cell 99 產生的 `parking_dg_results_<時間>.zip`（也會存一份在 Drive 的 `parking-dg/zips/`）。
"""

CELL0_CONFIG = r"""# Cell 0 — 設定
import os, sys, json, time, shutil, subprocess
from pathlib import Path

GITHUB_REPO = "timo893131/parking-dg"
BRANCH      = "claude/cool-bohr-mfrufo"   # 要跑哪個分支（PR 的分支名）
DATA_SOURCE = "hf"                        # "hf"：Hugging Face 鏡像，免帳號（預設）｜"kaggle"：需上傳 kaggle.json
CACHE_TAR_ON_DRIVE = False                # True：把 13GB 壓縮檔存一份到 Drive，下次斷線省下載時間（需 Drive 空間 ≥14GB）
                                          # 注意：即使 True，也只是把「單一大檔」從 Drive 複製回本機再解壓，訓練仍讀本機磁碟

LOCAL_TEST = os.environ.get("PDG_LOCAL_TEST") == "1"   # 只給 tests/ 用：合成資料、CPU、不掛 Drive
COLAB_CLI  = os.environ.get("PDG_COLAB_CLI") == "1"    # 由官方 Colab CLI 驅動（tools/colab_cli.sh）：repo 用上傳的、不掛 Drive
KAGGLE     = os.environ.get("PDG_KAGGLE") == "1"       # 在 Kaggle kernel 裡跑（tools/kaggle_kernel/）：repo 與續跑狀態來自掛載的 dataset
PLATFORM   = "kaggle" if KAGGLE else "colab"           # 結果檔名後綴／平台檢查名稱用，避免不同平台的結果互相覆蓋

if LOCAL_TEST:
    WORK       = Path(os.environ["PDG_WORK"])
    REPO       = Path(os.environ["PDG_REPO"])
    DRIVE_ROOT = WORK / "drive" / "parking-dg"
elif KAGGLE:
    WORK       = Path("/kaggle/temp")        # 暫存大空間：CCPD 解壓與 YOLO 切分（session 結束就清掉）
    REPO       = WORK / "parking-dg"
    DRIVE_ROOT = Path("/kaggle/working/pdg_state")   # 只有 /kaggle/working 會變成 kernel output：checkpoint、結果放這裡
else:
    WORK       = Path("/content")
    REPO       = WORK / "parking-dg"
    # Colab CLI 模式無法互動掛載 Drive：狀態寫 VM 本機磁碟，由 tools/colab_cli.sh 定期下載回來（續跑時再上傳）
    DRIVE_ROOT = WORK / "pdg_state" if COLAB_CLI else Path("/content/drive/MyDrive/parking-dg")

CCPD_DL   = WORK / "ccpd_dl"     # 壓縮檔（本機磁碟）
CCPD_RAW  = WORK / "ccpd"        # 解壓後（本機磁碟）
DS        = WORK / "ds"          # YOLO 格式（symlink 影像 + label，本機磁碟）
RUNS_DIR  = DRIVE_ROOT / "runs"  # checkpoint 寫 Drive，斷線可續跑

CCPD_HF_REPO   = "htkien95/ccpd2019"     # 與 Kaggle binh234/ccpd2019 同一顆檔（同 byte 數）
CCPD_KAGGLE    = "binh234/ccpd2019"
CCPD_TAR_NAME  = "CCPD2019.tar.xz"
CCPD_TAR_BYTES = 13164924944             # 兩個來源的檔案大小一致；內容由 Cell 5 的逐檔比對再驗證一次


def sh(cmd, check=True):
    # 執行 shell 指令並即時印出輸出；失敗就停下來，不默默往下跑
    print(f"$ {cmd}")
    r = subprocess.run(["bash", "-c", "set -o pipefail; " + cmd], cwd=REPO if REPO.exists() else WORK)
    if check and r.returncode != 0:
        raise RuntimeError(f"指令失敗（exit {r.returncode}）：{cmd}")
    return r.returncode


def mirror(src: Path, dst: Path, only_newer: bool):
    # 把 src 底下的檔案複製到 dst（保留相對路徑）。only_newer=True 時只在來源比較新才覆蓋。
    n = 0
    for f in src.rglob("*"):
        if not f.is_file():
            continue
        t = dst / f.relative_to(src)
        if only_newer and t.exists() and t.stat().st_mtime >= f.stat().st_mtime:
            continue
        t.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(f, t)
        n += 1
    return n


def sync_to_drive():
    # results/、reports/ 備份到 Drive（每個步驟結束都呼叫）
    n = sum(mirror(REPO / d, DRIVE_ROOT / d, only_newer=True) for d in ("results", "reports"))
    print(f"[sync] {n} 個檔案備份到 {DRIVE_ROOT}")


def exp_name(config):
    # config 檔 -> 實驗名稱（runs/<name>/）。LOCAL_TEST 用 --smoke，名稱前面會加 smoke_
    sys.path.insert(0, str(REPO))
    from src.utils import load_config
    n = load_config(REPO / "configs" / f"{config}.yaml")["name"]
    return f"smoke_{n}" if LOCAL_TEST else n


def run_completed(name):
    m = RUNS_DIR / name / "meta.json"
    return m.exists() and json.load(open(m)).get("completed", False)


def done(path):
    # 某步驟的輸出已存在（repo 或 Drive 上）就跳過
    p = REPO / path
    return p.exists()


print("LOCAL_TEST =", LOCAL_TEST, "| REPO =", REPO, "| DRIVE_ROOT =", DRIVE_ROOT)
"""

CELL1_GPU_DRIVE = r"""# Cell 1 — GPU 檢查 + 掛載 Google Drive（< 1 分鐘）
if not LOCAL_TEST:
    gpu = subprocess.run("nvidia-smi --query-gpu=name,memory.total --format=csv,noheader",
                         shell=True, capture_output=True, text=True).stdout.strip()
    print("GPU:", gpu or "（沒有 GPU！請到「執行階段 → 變更執行階段類型」選 T4）")
    if os.environ.get("PDG_CPU_ONLY") == "1":   # 只給 Colab CLI 在 GPU 配額用完時跑不需要 GPU 的步驟（表⑤）
        print("PDG_CPU_ONLY=1：不檢查 GPU；只能跑 Cell 13 這類不訓練的步驟")
    else:
        assert "T4" in gpu, "請改用 T4：表③ 要跟 Kaggle T4 上的 baseline 同級硬體，表④ 的 TensorRT 也以 T4 為準"
    if not (COLAB_CLI or KAGGLE):
        from google.colab import drive
        drive.mount("/content/drive")
for sub in ("runs", "results", "reports", "zips", "logs"):
    (DRIVE_ROOT / sub).mkdir(parents=True, exist_ok=True)
print("Drive 工作目錄：", DRIVE_ROOT)
"""

CELL2_CLONE = r"""# Cell 2 — clone repo（token 只存在這個 Python 行程的記憶體裡）
from getpass import getpass


def git_auth(args, token):
    # 帶 token 執行 git，但 token 不寫進 .git/config，輸出裡的 token 也會被遮掉
    url = f"https://x-access-token:{token}@github.com/{GITHUB_REPO}.git"
    r = subprocess.run(["git", *[a.replace("{URL}", url) for a in args]],
                       cwd=WORK, capture_output=True, text=True)
    out = (r.stdout + r.stderr).replace(token, "***")
    print(out.strip())
    if r.returncode != 0:
        raise RuntimeError("git 失敗，請確認 token 權限（需要這個 repo 的 Contents: Read）與分支名稱")


if LOCAL_TEST:
    print("LOCAL_TEST：略過 clone，直接用", REPO)
elif KAGGLE:
    # 程式碼來自 private dataset 裡的 git bundle（保留 commit hash 供追溯），不需要 GitHub token
    _b = sorted(Path("/kaggle/input").rglob("repo.bundle"))
    assert len(_b) == 1, f"找不到唯一的 repo.bundle：{_b}"
    if not (REPO / ".git").exists():
        sh(f"git clone -q '{_b[0]}' '{REPO}'")
    # 續跑：前一個 kernel 的 /kaggle/working/pdg_state 打包成 pdg_state.tgz 放在同一個 dataset
    _st = sorted(Path("/kaggle/input").rglob("pdg_state.tgz"))
    if _st and not any((DRIVE_ROOT / "runs").glob("*/meta.json")):
        sh(f"tar xzf '{_st[0]}' -C '{DRIVE_ROOT.parent}'")
        print("已從", _st[0], "還原 pdg_state")
    os.chdir(REPO)
elif COLAB_CLI:
    assert (REPO / "src").exists(), f"COLAB_CLI：找不到 {REPO}，請先用 tools/colab_cli.sh 上傳 repo"
    print("COLAB_CLI：repo 由 git bundle 上傳後 clone（不需要 GitHub token）")
    os.chdir(REPO)
else:
    _tok = getpass("GitHub token（輸入後不會顯示，也不會被儲存）：").strip()
    if not (REPO / ".git").exists():
        git_auth(["clone", "-q", "--branch", BRANCH, "{URL}", str(REPO)], _tok)
    else:
        git_auth(["-C", str(REPO), "fetch", "-q", "{URL}", BRANCH], _tok)
        sh("git checkout -q FETCH_HEAD")
    sh(f"git remote set-url origin https://github.com/{GITHUB_REPO}.git")   # 確保 remote 裡沒有 token
    del _tok
    os.chdir(REPO)
sh("git log -1 --oneline")
"""

CELL3_PIP = r"""# Cell 3 — 安裝套件（1–2 分鐘）
if LOCAL_TEST:
    print("LOCAL_TEST：略過 pip install")
else:
    sh("pip install -q -r requirements-colab.txt")
    sh("apt-get -qq install -y fonts-noto-cjk > /dev/null")   # 圖表中文字型，沒有的話中文會變方框
import ultralytics
print("ultralytics", ultralytics.__version__)
if not LOCAL_TEST:
    assert ultralytics.__version__ == "8.4.127", "版本要跟 baseline 一致，見 requirements-colab.txt 的說明"
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

# 把 Drive 上已有的結果拉回 repo（斷線重開時，已完成的步驟就能被偵測到而跳過）。
# only_newer：只在 Drive 版本比較新時才覆蓋，不會用舊檔蓋掉 repo 裡剛 pull 下來的版本。
for d in ("results", "reports"):
    if (DRIVE_ROOT / d).exists():
        print(f"[restore] {d}: {mirror(DRIVE_ROOT / d, REPO / d, only_newer=True)} 個檔案從 Drive 拉回")
"""

CELL4_DATA = r"""# Cell 4 — 下載 CCPD 到 Colab 本機磁碟並解壓（20–35 分鐘）
# 只寫本機磁碟（/content），不寫 repo、不從 Drive 讀訓練資料。
def ccpd_ready():
    return any(CCPD_RAW.glob("**/ccpd_base")) if CCPD_RAW.exists() else False


if LOCAL_TEST:
    # 合成的 CCPD 風格資料（只驗證管線，不產生任何實驗數字）
    if not ccpd_ready():
        sh(f"python -m src.data.make_synth --out '{CCPD_RAW}/CCPD2019' --n 240 --n-sub 40")
elif ccpd_ready():
    print("CCPD 已解壓在", CCPD_RAW, "，跳過下載")
elif KAGGLE:
    # 掛載的 binh234/ccpd2019：路徑可能是巢狀的，用大小確認不是同名的空 dataset（KAGGLE_RUNNER.md 記錄過這個坑）
    _tars = [t for t in Path("/kaggle/input").rglob(CCPD_TAR_NAME) if t.stat().st_size == CCPD_TAR_BYTES]
    assert _tars, f"/kaggle/input 底下找不到大小 {CCPD_TAR_BYTES} 的 {CCPD_TAR_NAME}"
    CCPD_RAW.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    sh(f"xz -T0 -dc '{_tars[0]}' | tar -x -C '{CCPD_RAW}' --exclude='*ccpd_np*'")
    print(f"從 {_tars[0]} 解壓完成，耗時 {(time.time()-t0)/60:.1f} 分鐘")
else:
    CCPD_DL.mkdir(parents=True, exist_ok=True)
    tar = CCPD_DL / CCPD_TAR_NAME
    drive_tar = DRIVE_ROOT / "cache" / CCPD_TAR_NAME
    t0 = time.time()
    if drive_tar.exists() and drive_tar.stat().st_size == CCPD_TAR_BYTES:
        print("從 Drive 快取複製單一壓縮檔（不是逐張讀圖）")
        shutil.copy(drive_tar, tar)
    elif DATA_SOURCE == "hf":
        from huggingface_hub import hf_hub_download
        hf_hub_download(repo_id=CCPD_HF_REPO, repo_type="dataset", filename=CCPD_TAR_NAME,
                        local_dir=str(CCPD_DL))
    elif DATA_SOURCE == "kaggle":
        kj = Path.home() / ".kaggle" / "kaggle.json"
        if not kj.exists():
            from google.colab import files
            print("請上傳 kaggle.json（Kaggle → Settings → API → Create New Token）")
            up = files.upload()
            kj.parent.mkdir(parents=True, exist_ok=True)
            kj.write_bytes(up["kaggle.json"])
            kj.chmod(0o600)
            Path("kaggle.json").unlink(missing_ok=True)   # files.upload 會在 cwd 留一份，刪掉，避免被 git add
        sh(f"kaggle datasets download -d {CCPD_KAGGLE} -p '{CCPD_DL}' --unzip")
        found = list(CCPD_DL.glob(f"**/{CCPD_TAR_NAME}"))
        assert found, "Kaggle 下載後找不到 CCPD2019.tar.xz"
        if found[0] != tar:
            shutil.move(str(found[0]), tar)
    else:
        raise ValueError(DATA_SOURCE)
    size = tar.stat().st_size
    print(f"下載完成 {size/1e9:.2f} GB，耗時 {(time.time()-t0)/60:.1f} 分鐘")
    assert size == CCPD_TAR_BYTES, f"檔案大小 {size} 跟預期 {CCPD_TAR_BYTES} 不同，來源可能不是官方 CCPD2019"

    if CACHE_TAR_ON_DRIVE and not drive_tar.exists():
        drive_tar.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(tar, drive_tar)

    CCPD_RAW.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    # ccpd_np（無車牌）不需要，跳過可省空間
    sh(f"xz -T0 -dc '{tar}' | tar -x -C '{CCPD_RAW}' --exclude='*ccpd_np*'")
    print(f"解壓完成，耗時 {(time.time()-t0)/60:.1f} 分鐘")
    tar.unlink()   # 釋放 13GB 本機空間
sh(f"find '{CCPD_RAW}' -maxdepth 2 -type d")
sh(f"df -h '{WORK}' | tail -1" if not LOCAL_TEST else "true")
"""

CELL5_DS = r"""# Cell 5 — 依 manifest 逐檔重建「同一份」切分 + 健檢（2–4 分鐘）
# 不重新抽樣：results/ccpd_manifest.json 記錄了 baseline 訓練時的每一個檔名，
# 這裡逐檔找回來。任何一個檔名找不到就失敗——這同時驗證了下載來源跟原始 CCPD2019 一致。
if LOCAL_TEST:
    # 合成資料沒有對應的正式 manifest：先照常抽樣產生一份，再用 --from-manifest 走一次重建路徑
    sh(f"python -m src.data.ccpd_to_yolo --data-root '{CCPD_RAW}' --out '{WORK}/ds_sampled' "
       f"--n-train 160 --n-val 40 --n-test 40")
    MANIFEST = WORK / "ds_sampled" / "manifest.json"
else:
    MANIFEST = REPO / "results" / "ccpd_manifest.json"

if not (DS / "manifest.json").exists():
    sh(f"python -m src.data.ccpd_to_yolo --data-root '{CCPD_RAW}' --out '{DS}' --from-manifest '{MANIFEST}'")
SANITY_OUT = f"reports/data_sanity_{PLATFORM}.md" if not LOCAL_TEST else f"{WORK}/data_sanity_test.md"
sh(f"python -m src.data.sanity --ds '{DS}' --out '{SANITY_OUT}'")
sync_to_drive()
"""

CELL6_TABLE1_CHECK = r"""# Cell 6 — 平台重現性檢查（5–10 分鐘）
# 同一顆 baseline 權重（Kaggle 訓練、已在 repo）在 Colab 上對同一份切分重跑表①。
# 預期跟 results/baseline_eval.json 幾乎一致；若差很多，代表 Colab 環境/資料有問題，後面的表都不該信。
WEIGHTS_BASELINE = "runs/baseline/weights/best.pt"
CHECK_EXP = f"baseline_{PLATFORM}check" if not LOCAL_TEST else "smoke_colabcheck"
if not done(f"results/{CHECK_EXP}_eval.json"):
    sh(f"python -m src.eval --weights {WEIGHTS_BASELINE} --ds '{DS}' --exp {CHECK_EXP} --out results/ --no-report")
a = {r["split"]: r for r in json.load(open(REPO / "results" / "baseline_eval.json"))["rows"]}
b = {r["split"]: r for r in json.load(open(REPO / "results" / f"{CHECK_EXP}_eval.json"))["rows"]}
print(f"{'split':16s} {'原始 mAP50-95':>16s} {PLATFORM + ' mAP50-95':>15s} {'差':>8s}")
for s in a:
    if s in b:
        print(f"{s:16s} {a[s]['map50_95']:16.4f} {b[s]['map50_95']:15.4f} {b[s]['map50_95']-a[s]['map50_95']:+8.4f}")
sync_to_drive()
"""

CELL7_TABLE2 = r"""# Cell 7 — 重跑表②（10–20 分鐘）
# 舊版 baseline_degradation.json 的 L0（無擾動）是借用表①的數字；這次在同一批 val 前 300 張上實測 L0，
# 同時記錄 mAP@0.5:0.95（本專案主要指標）。
DEG_EXP = "baseline" if not LOCAL_TEST else "smoke"
DEG_W = WEIGHTS_BASELINE
DEG_N = 300 if not LOCAL_TEST else 20
_deg = REPO / "results" / f"{DEG_EXP}_degradation.json"
if not (_deg.exists() and "l0_row" in json.load(open(_deg))):
    sh(f"python -m src.eval_degradation --weights {DEG_W} --ds '{DS}' --exp {DEG_EXP} "
       f"--out results/ --n-images {DEG_N}")
else:
    print("表② 已含 L0 實測，跳過")
sync_to_drive()
"""

CELL8_TRAIN = r"""# Cell 8 — 表③ 訓練（每個設定 T4 約 2–3 小時；共 6–9 小時，可分多個 session）
# 每個設定相對 baseline 只改一個因素（見 configs/exp_*.yaml 與 src/augment.py）。
# checkpoint 寫在 Drive；斷線後重新執行 Cell 0–5 再執行這格，會從 last.pt 接續、已完成的跳過。
TRAIN_CONFIGS = ["exp_physaug", "exp_physaug_strong", "exp_clahe"] if not LOCAL_TEST else ["exp_physaug"]
# 分批：PDG_TRAIN_ONLY 只訓練這幾個（逗號分隔）；其餘設定若已完成，Cell 9 照樣會評估
_only = [c for c in os.environ.get("PDG_TRAIN_ONLY", "").split(",") if c]
TRAIN_NOW = [c for c in TRAIN_CONFIGS if c in _only] if _only else TRAIN_CONFIGS
SMOKE_FLAG = "--smoke" if LOCAL_TEST else ""
for c in TRAIN_NOW:
    name = exp_name(c)
    if run_completed(name):
        print(f"{name} 已完成，跳過")
        continue
    log = DRIVE_ROOT / "logs" / f"train_{name}.log"
    t0 = time.time()
    sh(f"python -m src.train --config configs/{c}.yaml --ds '{DS}' --runs-dir '{RUNS_DIR}' --resume {SMOKE_FLAG} "
       f"2>&1 | tee -a '{log}'")
    print(f"{name} 本次耗時 {(time.time()-t0)/3600:.2f} 小時")
"""

CELL9_EVAL3 = r"""# Cell 9 — 表③ 評估（每個模型 10–15 分鐘）+ 產報告
# baseline 也在同一環境重新評估，表③ 內所有數字彼此可比。
T3_MODELS = {"baseline": (WEIGHTS_BASELINE, ""),
             "baseline_testclahe": (WEIGHTS_BASELINE, "--preprocess clahe")}   # 同一顆 baseline，只在測試端加 CLAHE
for c in TRAIN_CONFIGS:
    name = exp_name(c)
    if run_completed(name):
        T3_MODELS[name] = (RUNS_DIR / name / "weights" / "best.pt", "")
    else:
        print(f"⚠️ {name} 尚未訓練完成，表③ 會標為「未測」")
for exp, (w, extra) in T3_MODELS.items():
    sh(f"python -m src.eval_table3 run --exp {exp} --weights '{w}' --ds '{DS}' --n-pert {DEG_N} {extra}")
sh("python -m src.eval_table3 render")
print(open(REPO / "results" / "table3" / "summary.json").read())
sync_to_drive()
"""

CELL10_SEED = r"""# Cell 10 —（選用）最佳設定再跑一次 seed=1（2–3 小時 + 評估 15 分鐘）
# 最佳設定由 Cell 9 依「事先定的規則」選出（7 個非 Base 真實子集平均 Δ mAP@0.5:0.95 最大）。
RUN_SEED2 = False   # 時間夠再改成 True
BEST = json.load(open(REPO / "results" / "table3" / "summary.json")).get("best_exp")
print("最佳設定：", BEST)
if RUN_SEED2 and BEST:
    cfg = next(c for c in TRAIN_CONFIGS if exp_name(c) == BEST)
    name = f"{BEST}_s1"
    if not run_completed(name):
        sh(f"python -m src.train --config configs/{cfg}.yaml --ds '{DS}' --runs-dir '{RUNS_DIR}' --resume --seed 1 "
           f"{SMOKE_FLAG} 2>&1 | tee -a '{DRIVE_ROOT / 'logs' / f'train_{name}.log'}'")
    sh(f"python -m src.eval_table3 run --exp {name} --weights '{RUNS_DIR / name / 'weights' / 'best.pt'}' "
       f"--ds '{DS}' --n-pert {DEG_N}")
    sh("python -m src.eval_table3 render")
    sync_to_drive()
"""

CELL11_FAIL = r"""# Cell 11 — 失敗案例分析（5–10 分鐘）：baseline vs 最佳設定，在表① 掉最多的 3 個子集
FAIL_LIMIT = "" if not LOCAL_TEST else "--limit 10"
models = f"--model baseline={WEIGHTS_BASELINE}"
if BEST:
    pre = json.load(open(RUNS_DIR / BEST / "meta.json"))["config"].get("preprocess")
    models += f" --model {BEST}={RUNS_DIR / BEST / 'weights' / 'best.pt'}" + (":clahe" if pre == "clahe" else "")
sh(f"python -m src.failure_analysis {models} --ds '{DS}' {FAIL_LIMIT}")
sync_to_drive()
"""

CELL12_EDGE = r"""# Cell 12 — 表④ 邊緣部署成本（每個模型 25–40 分鐘）
# 延遲：模型前向、batch=1、暖機 20 次後量 200 次（p50/p95）。精度：val 前 500 張 + DB 前 500 張，
# INT8 校正用 train 前 300 張（不含任何評估影像）。本環境（Claude 的 CPU）另外量過 CPU 延遲，見 results/edge/*_local.json。
if not LOCAL_TEST:
    sh("pip install -q tensorrt")   # ultralytics 匯出 engine 需要；Colab 已有 CUDA
EDGE_MODELS = {"baseline": WEIGHTS_BASELINE}
if BEST:
    EDGE_MODELS[BEST] = RUNS_DIR / BEST / "weights" / "best.pt"
for tag, w in EDGE_MODELS.items():
    if not done(f"results/edge/{tag}_cpu_{PLATFORM}.json"):
        sh(f"python -m src.edge_bench run --tag {tag} --weights '{w}' --device cpu --ds '{DS}' --suffix _{PLATFORM}")
    if not LOCAL_TEST and not done(f"results/edge/{tag}_cuda_{PLATFORM}.json"):
        sh(f"python -m src.edge_bench run --tag {tag} --weights '{w}' --device cuda --ds '{DS}' --trt --suffix _{PLATFORM}")
sh("python -m src.edge_bench render")
sync_to_drive()
"""

CELL13_RISK = r"""# Cell 13 — 表⑤ 場域風險預檢（15–25 分鐘）
# 需要 Cell 7 的表②結果（含 L0 實測）與擾動 split。指標只讀圖片；真實 mAP 只用來驗證相關性。
# 表⑤ 已有正式結果（且已審查）就不重跑，避免換平台時被覆蓋；要重跑請先移走 results/site_risk.json
if not LOCAL_TEST and done("results/site_risk.json"):
    print("表⑤ 已有 results/site_risk.json，跳過")
else:
    RISK_EXP = "baseline" if not LOCAL_TEST else "smoke_risk"
    RISK_REF = 500 if not LOCAL_TEST else 60
    EVAL_JSON = "results/baseline_eval.json" if not LOCAL_TEST else f"results/{CHECK_EXP}_eval.json"
    # 換新 VM 續跑時 Cell 7 會因為表② 已有結果而跳過，擾動 split 不會被建出來：這裡補建（同一函式、同 seed、同前 DEG_N 張）
    from src.perturb import DIMENSIONS, LEVELS, apply_split, materialize_identity
    _vi, _vl = DS / "images" / "val", DS / "labels" / "val"
    if not (DS / "images" / "pert_none_L0").is_dir():
        materialize_identity(_vi, _vl, DS, n_images=DEG_N)
    for _d in DIMENSIONS:
        for _lv in LEVELS:
            if not (DS / "images" / f"pert_{_d}_{_lv}").is_dir():
                print("重建擾動 split：", apply_split(_vi, _vl, _d, _lv, DS, seed=0, n_images=DEG_N))
    sh(f"python -m src.risk --weights {WEIGHTS_BASELINE} --ds '{DS}' --exp {RISK_EXP} --eval-json {EVAL_JSON} "
       f"--deg-json results/{DEG_EXP}_degradation.json --n-ref {RISK_REF}")
    # CLI 示範：把一個資料夾當成「新場域」丟進去（這裡用 Challenge 子集示範；它本身也在驗證集裡，只是展示輸出格式）
    CALIB = "results/site_risk.json" if not LOCAL_TEST else "results/smoke_site_risk.json"
    sh(f"python -m src.risk_check '{DS}/images/test_challenge' --calib {CALIB} --json results/risk_check_example.json "
       f"| tee reports/risk_check_example.txt")
    sync_to_drive()
"""

CELL99_PACK = r"""# Cell 99 — 打包（< 1 分鐘）：results/ reports/ runs/*/weights/best.pt runs/*/meta.json
stamp = time.strftime("%Y%m%d_%H%M")
ZIP = DRIVE_ROOT / "zips" / f"parking_dg_results_{stamp}.zip"
sh(f"python -m src.pack_results --runs-dir '{RUNS_DIR}' --ds '{DS}' --out '{ZIP}'")
print("已存到 Drive：", ZIP)
if not (LOCAL_TEST or COLAB_CLI or KAGGLE):
    from google.colab import files
    files.download(str(ZIP))
"""


def build() -> nbf.NotebookNode:
    nb = nbf.v4.new_notebook()
    nb.metadata = {
        "accelerator": "GPU",
        "colab": {"gpuType": "T4", "provenance": []},
        "kernelspec": {"display_name": "Python 3", "name": "python3"},
        "language_info": {"name": "python"},
    }
    cells = [nbf.v4.new_markdown_cell(MD_HEADER)]
    for src in (CELL0_CONFIG, CELL1_GPU_DRIVE, CELL2_CLONE, CELL3_PIP, CELL4_DATA, CELL5_DS,
                CELL6_TABLE1_CHECK, CELL7_TABLE2, CELL8_TRAIN, CELL9_EVAL3, CELL10_SEED, CELL11_FAIL,
                CELL12_EDGE, CELL13_RISK, CELL99_PACK):
        cells.append(nbf.v4.new_code_cell(src.strip("\n")))
    for i, c in enumerate(cells):
        c.id = f"cell-{i:02d}"   # 固定 id：重新產生時 diff 乾淨，CI 能檢查 notebook 與產生器同步
    nb.cells = cells
    return nb


def main() -> None:
    nb = build()
    OUT.parent.mkdir(parents=True, exist_ok=True)
    nbf.write(nb, OUT)
    print(f"wrote {OUT}（{len(nb.cells)} cells）")


if __name__ == "__main__":
    sys.exit(main())
