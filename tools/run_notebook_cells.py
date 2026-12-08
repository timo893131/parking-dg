"""在 Colab VM 上（由官方 Colab CLI 驅動）於背景依序執行 notebook 的 code cells。

    python tools/run_notebook_cells.py notebooks/colab_runner.ipynb --cells 0-7
    python tools/run_notebook_cells.py notebooks/colab_runner.ipynb --cells 0,2,3,5,8

- 所有 cell 共用同一個 namespace（跟在 Jupyter 裡依序按 Run 一樣）
- cell 編號取自每格第一行的 "# Cell N"；Cell 99 是打包
- 任何一格丟出例外就停下來，exit code 1；不跳過失敗的步驟
- 每格開始/結束都印時間戳記，方便從 log 看進度與耗時

只做「執行」，不含任何實驗邏輯；實驗邏輯全在 notebook（由 tools/build_colab_notebook.py 產生）與 src/。
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import time
import traceback
from pathlib import Path


def parse_cells(spec: str) -> list[int]:
    out: list[int] = []
    for part in spec.split(","):
        part = part.strip()
        if "-" in part:
            a, b = part.split("-")
            out += list(range(int(a), int(b) + 1))
        elif part:
            out.append(int(part))
    return out


def load_cells(nb_path: Path) -> dict[int, str]:
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    cells = {}
    for c in nb["cells"]:
        if c["cell_type"] != "code":
            continue
        src = "".join(c["source"]) if isinstance(c["source"], list) else c["source"]
        m = re.match(r"#\s*Cell\s+(\d+)", src)
        if m:
            cells[int(m.group(1))] = src
    return cells


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("notebook")
    ap.add_argument("--cells", required=True, help="例如 0-7 或 0,2,3,5,8,99")
    args = ap.parse_args()

    cells = load_cells(Path(args.notebook))
    wanted = parse_cells(args.cells)
    missing = [i for i in wanted if i not in cells]
    if missing:
        print(f"notebook 裡沒有這些 cell：{missing}（有的：{sorted(cells)}）")
        return 2

    ns: dict = {"__name__": "__main__"}
    t_all = time.time()
    for i in wanted:
        t0 = time.time()
        print(f"\n===== [{time.strftime('%Y-%m-%d %H:%M:%S')}] Cell {i} 開始 =====", flush=True)
        try:
            exec(compile(cells[i], f"<cell {i}>", "exec"), ns)
        except BaseException:
            traceback.print_exc()
            print(f"===== Cell {i} 失敗（{(time.time() - t0) / 60:.1f} 分鐘）=====", flush=True)
            return 1
        print(f"===== [{time.strftime('%Y-%m-%d %H:%M:%S')}] Cell {i} 完成（{(time.time() - t0) / 60:.1f} 分鐘）=====",
              flush=True)
    print(f"\nALL DONE：{wanted}，共 {(time.time() - t_all) / 3600:.2f} 小時", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
