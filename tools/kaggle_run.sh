#!/usr/bin/env bash
# 在 Kaggle 上跑 notebooks/colab_runner.ipynb（Kaggle 模式），完全不開瀏覽器。
#
#   tools/kaggle_run.sh code  CELLS [TRAIN_ONLY] [STATE_TGZ]   # 上傳/更新 private dataset <user>/parking-dg-code
#   tools/kaggle_run.sh push                                   # 推 kernel <user>/parking-dg-train（T4、private、開網路）並開始執行
#   tools/kaggle_run.sh status                                 # kernel 狀態
#   tools/kaggle_run.sh output                                 # 下載 kernel 輸出到 kaggle_state/（已在 .gitignore）
#
# 程式碼一律用「已 push 的 HEAD」打成 git bundle（保留 commit hash 供追溯），不需要 GitHub token。
# 帳號：KAGGLE_USER（預設 tim8989）。token 由環境提供，這個腳本不讀寫任何 token 檔。
set -euo pipefail
cd "$(dirname "$0")/.."
U=${KAGGLE_USER:-tim8989}; export KAGGLE_USER=$U
KG="python tools/kaggle_cli.py"
STAGE=${PDG_KAGGLE_STAGE:-/tmp/pdg_kaggle_stage}
CMD=${1:?usage: code|push|status|output}
case "$CMD" in
  code)
    CELLS=${2:?cells，例如 0-6,8}; TRAIN_ONLY=${3:-}; STATE=${4:-}
    git fetch -q origin "$(git branch --show-current)"
    [ "$(git rev-parse HEAD)" = "$(git rev-parse FETCH_HEAD)" ] || { echo "HEAD 尚未 push，先 push 再上傳"; exit 1; }
    rm -rf "$STAGE/code"; mkdir -p "$STAGE/code"
    git bundle create "$STAGE/code/repo.bundle" HEAD >/dev/null
    printf '{"cells": "%s", "train_only": "%s", "commit": "%s"}\n' "$CELLS" "$TRAIN_ONLY" "$(git rev-parse --short HEAD)" \
      > "$STAGE/code/run_config.json"
    [ -n "$STATE" ] && cp "$STATE" "$STAGE/code/pdg_state.tgz"
    printf '{"title": "parking-dg-code", "id": "%s/parking-dg-code", "licenses": [{"name": "other"}]}\n' "$U" \
      > "$STAGE/code/dataset-metadata.json"
    if $KG datasets status "$U/parking-dg-code" >/dev/null 2>&1; then
      $KG datasets version -p "$STAGE/code" -m "$(cat "$STAGE/code/run_config.json")"
    else
      $KG datasets create -p "$STAGE/code"     # 預設 private
    fi
    ;;
  push)
    rm -rf "$STAGE/kernel"; mkdir -p "$STAGE/kernel"
    cp tools/kaggle_kernel/runner.py "$STAGE/kernel/"
    cat > "$STAGE/kernel/kernel-metadata.json" <<JSON
{"id": "$U/parking-dg-train", "title": "parking-dg-train", "code_file": "runner.py", "language": "python",
 "kernel_type": "script", "is_private": "true", "enable_gpu": "true", "enable_tpu": "false",
 "enable_internet": "true", "machine_shape": "NvidiaTeslaT4",
 "dataset_sources": ["binh234/ccpd2019", "$U/parking-dg-code"],
 "competition_sources": [], "kernel_sources": [], "model_sources": []}
JSON
    $KG kernels push -p "$STAGE/kernel" --accelerator NvidiaTeslaT4
    ;;
  status) $KG kernels status "$U/parking-dg-train" ;;
  output)
    rm -rf kaggle_state; mkdir -p kaggle_state
    $KG kernels output "$U/parking-dg-train" -p kaggle_state
    ;;
  *) echo "unknown $CMD"; exit 2 ;;
esac
