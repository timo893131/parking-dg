"""產生合成的 CCPD 風格資料，供本機離線煙霧測試。

存在理由：MacBook 上不會有 CCPD（資料留在 Kaggle）。但我們需要在推上雲端
之前確認整條管線是通的。這支腳本產生假影像 + 正確的 CCPD 檔名編碼，
讓 ccpd_to_yolo.py -> train.py -> eval.py 整條路徑能在本機完整跑一遍。

這些影像不用於任何實驗結果，只用來驗證管線。
"""
from __future__ import annotations

import argparse
import random
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

W, H = 720, 1160  # CCPD 的原生解析度


def make_one(rng: random.Random, out_dir: Path) -> None:
    npr = np.random.default_rng(rng.randrange(2**31))

    # 背景：帶雜訊的漸層，模擬街景
    grad = np.linspace(40, 180, H, dtype=np.float32)[:, None]
    img = np.repeat(grad, W, axis=1)[:, :, None].repeat(3, axis=2)
    img += npr.normal(0, 12, img.shape)
    img = np.clip(img, 0, 255).astype(np.uint8)
    im = Image.fromarray(img)
    d = ImageDraw.Draw(im)

    # 車牌矩形：位置與大小隨機，貼近 CCPD 的分佈
    bw = rng.randint(90, 260)
    bh = int(bw * rng.uniform(0.28, 0.38))
    x1 = rng.randint(20, W - bw - 20)
    y1 = rng.randint(int(H * 0.25), int(H * 0.75))
    x2, y2 = x1 + bw, y1 + bh

    d.rectangle([x1, y1, x2, y2], fill=(20, 60, 160), outline=(230, 230, 230), width=3)
    for i in range(6):  # 假字元
        cx = x1 + int(bw * (0.10 + i * 0.14))
        d.rectangle(
            [cx, y1 + bh // 4, cx + max(4, bw // 22), y2 - bh // 4],
            fill=(240, 240, 240),
        )

    # 組出合法的 CCPD 檔名（只有第 3 個欄位會被解析，其餘填佔位值）
    area = int(bw * bh / (W * H) * 1000)
    name = (
        f"{area:03d}-90_90-{x1}&{y1}_{x2}&{y2}"
        f"-{x2}&{y2}_{x1}&{y2}_{x1}&{y1}_{x2}&{y1}"
        f"-0_0_22_27_27_33_16-37-15.jpg"
    )
    im.save(out_dir / name, quality=85)


def main() -> None:
    ap = argparse.ArgumentParser(description="產生合成 CCPD 風格資料")
    ap.add_argument("--out", default="data/synth", help="輸出根目錄")
    ap.add_argument("--n", type=int, default=240, help="ccpd_base 的張數")
    ap.add_argument("--n-sub", type=int, default=40, help="每個假子集的張數")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    rng = random.Random(args.seed)
    root = Path(args.out)

    plan = {"ccpd_base": args.n}
    for s in ("ccpd_db", "ccpd_fn", "ccpd_rotate", "ccpd_tilt",
              "ccpd_weather", "ccpd_blur", "ccpd_challenge"):
        plan[s] = args.n_sub

    for sub, n in plan.items():
        d = root / sub
        d.mkdir(parents=True, exist_ok=True)
        for _ in range(n):
            make_one(rng, d)
        print(f"  {sub}: {n}")

    print(f"\n完成。合成資料在 {root}")
    print("注意：這些影像只用於驗證管線，不可用於任何實驗結論。")


if __name__ == "__main__":
    main()
