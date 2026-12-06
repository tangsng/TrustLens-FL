#!/bin/bash
# collect_logs.sh <h100|v100> -- archive the experiment driver logs and an environment/GPU
# snapshot of one node into JSS_FL_Paper/logs/<node>/.
# Uses the shared skill library (no hand-rolled ssh, no password temp files).
set -uo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$HERE/../../.." && pwd)"
DEST="$ROOT/logs/${1:?node}"
SKILLS="$HOME/.workbuddy/skills"
. "$SKILLS/h100-cluster-runner/scripts/_remote-common.sh"
case "$1" in
  v100) RN_LIBDIR="$SKILLS/gpu-server-runner/scripts" ;;
  h100) RN_LIBDIR="$SKILLS/h100-cluster-runner/scripts" ;;
  *) echo "usage: collect_logs.sh <h100|v100>" >&2; exit 1 ;;
esac
. "$RN_LIBDIR/_node.sh"
rn_init || exit 1
mkdir -p -- "$DEST"

# 1) environment snapshot (output of one ssh command written straight to a local file)
rn_ssh 'echo "node: $(hostname)"
echo "collected: $(date)"
uptime
nvidia-smi --query-gpu=index,name,driver_version,memory.total --format=csv
python3 -c "import torch,torchvision,sys; print(\"python\", sys.version.split()[0], \"torch\", torch.__version__, \"torchvision\", torchvision.__version__)"
echo; echo "== driver logs =="; ls -la runs/trustlens_*.log 2>/dev/null
echo; echo "== result directories on the node =="; ls runs/trustlens_results 2>/dev/null | wc -l' > "$DEST/env_and_run_logs.txt" || { echo "collect_logs: could not read the environment of $1" >&2; exit 1; }

# 2) the driver logs (one tar stream; the remote shell expands the glob)
# (cd first: the remote shell expands the glob before tar's -C would take effect)
rn_pull_stream 'cd runs && tar -czf - trustlens_*.log' | tar -xzf - -C "$DEST" || { echo "collect_logs: log transfer failed" >&2; exit 1; }

# 3) the aggregate as computed on the node (for the record)
rn_pull_dir projects/trustlens_fl/analysis "$DEST" >/dev/null

echo "collected -> $DEST : $(ls "$DEST" | wc -l | tr -d ' ') files"
sed -n '1,6p' "$DEST/env_and_run_logs.txt"
