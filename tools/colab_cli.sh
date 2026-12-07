#!/usr/bin/env bash
# 用官方 Google Colab CLI（pip install google-colab-cli）在 Colab VM 上跑 notebooks/colab_runner.ipynb，
# 不需要開瀏覽器、不需要 GitHub token、不掛 Drive。
#
#   tools/colab_cli.sh up      [session]          # 上傳 repo（git bundle）並在 VM 上 clone
#   tools/colab_cli.sh start   [session] CELLS    # 背景執行指定 cells，例如 0-7 或 0,2,3,5,8
#   tools/colab_cli.sh tail    [session] [N]      # 看背景 log 最後 N 行
#   tools/colab_cli.sh pull    [session]          # 把 VM 上的 pdg_state（runs/ results/ reports/ zips/）打包下載到 colab_state/
#   tools/colab_cli.sh push-state [session]       # 新 VM 續跑：把 colab_state/ 的 checkpoint 傳回去
#
# GPU 配額用完時：colab new 不加 --gpu，PDG_CPU_ONLY=1 tools/colab_cli.sh start <session> 0-7,13（只跑表⑤）
# 前置：colab new -s <session> --gpu T4（登入一次：colab sessions）
# 注意：VM 是暫時的；長時間訓練期間請定期 pull，VM 被回收時才能用 push-state 從 last.pt 接續。
set -euo pipefail
cd "$(dirname "$0")/.."
CMD=${1:?usage: up|start|tail|pull|push-state}
S=${2:-pdg}
NB=notebooks/colab_runner.ipynb
LOCAL_STATE=${PDG_LOCAL_STATE:-colab_state}        # 已在 .gitignore；確認無誤的結果再拷進 results/

rexec() { colab exec -s "$S"; }

case "$CMD" in
  up)
    b=$(mktemp -d)/repo.bundle
    git bundle create "$b" HEAD >/dev/null
    colab upload -s "$S" "$b" /content/repo.bundle
    printf '%s\n' '!rm -rf /content/parking-dg && git clone -q /content/repo.bundle /content/parking-dg && cd /content/parking-dg && git log -1 --oneline' | rexec
    ;;
  start)
    CELLS=${3:?需要 cells，例如 0-7}
    printf '%s\n' \
      "import subprocess, os" \
      "os.makedirs('/content/pdg_state/logs', exist_ok=True)" \
      "log = open('/content/pdg_state/logs/pipeline.log', 'a')" \
      "p = subprocess.Popen(['python', 'tools/run_notebook_cells.py', '$NB', '--cells', '$CELLS'], cwd='/content/parking-dg'," \
      "                     env={**os.environ, 'PDG_COLAB_CLI': '1', 'PYTHONUNBUFFERED': '1', 'MPLBACKEND': 'Agg', 'PDG_CPU_ONLY': '${PDG_CPU_ONLY:-0}'}," \
      "                     stdout=log, stderr=subprocess.STDOUT, start_new_session=True)" \
      "open('/content/pdg_state/pipeline.pid', 'w').write(str(p.pid)); print('started pid', p.pid)" | rexec
    ;;
  tail)
    N=${3:-30}
    printf '%s\n' "import os; pid=open('/content/pdg_state/pipeline.pid').read().strip() if os.path.exists('/content/pdg_state/pipeline.pid') else ''" \
      "alive = bool(pid) and os.path.exists(f'/proc/{pid}')" \
      "print('RUNNING' if alive else 'NOT RUNNING', pid)" \
      "print(''.join(open('/content/pdg_state/logs/pipeline.log', errors='replace').readlines()[-$N:]))" | rexec
    ;;
  pull)
    printf '%s\n' "!cd /content && tar czf /content/pdg_state.tgz --exclude='*/weights/last.pt.tmp' pdg_state && ls -la /content/pdg_state.tgz" | rexec
    mkdir -p "$LOCAL_STATE"
    colab download -s "$S" /content/pdg_state.tgz "$LOCAL_STATE/pdg_state.tgz"
    tar xzf "$LOCAL_STATE/pdg_state.tgz" -C "$LOCAL_STATE"
    echo "已下載到 $LOCAL_STATE/pdg_state"
    ;;
  push-state)
    tar czf /tmp/pdg_state_push.tgz -C "$LOCAL_STATE" pdg_state
    colab upload -s "$S" /tmp/pdg_state_push.tgz /content/pdg_state_push.tgz
    printf '%s\n' '!cd /content && tar xzf pdg_state_push.tgz && ls pdg_state' | rexec
    ;;
  *) echo "unknown command $CMD"; exit 2 ;;
esac
