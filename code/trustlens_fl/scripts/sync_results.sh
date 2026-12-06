#!/bin/bash
# sync_results.sh -- collect TrustLens-FL experiment results from the GPU servers.
#
#   bash sync_results.sh pull v100|h100      -> pull ~/runs/trustlens_results into
#                                              JSS_FL_Paper/results/<node>/<exp>/...
#   bash sync_results.sh relay v100 h100     -> copy runs finished on the source node (suites
#   bash sync_results.sh relay h100 v100        dyn + static DBA) into the destination node's
#                                              results dir so that its driver skips them
#   bash sync_results.sh artifacts v100|h100 -> pull the generated figures/tables/numbers.tex
#                                              and aggregate.json into the paper folder
#
# All ssh/tar plumbing comes from the shared skill library
# (~/.workbuddy/skills/h100-cluster-runner/scripts/_remote-common.sh): stdin discipline,
# no password temp files, remote paths resolved on the node, verified directory transfers.
set -uo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
LOCAL_ROOT="$(cd "$HERE/../../.." && pwd)/results"          # JSS_FL_Paper/results
PAPER="$(cd "$HERE/../../.." && pwd)/paper"
ANALYSIS="$(cd "$HERE/../../.." && pwd)/analysis"
REMOTE_DIR="runs/trustlens_results"
SKILLS="$HOME/.workbuddy/skills"
. "$SKILLS/h100-cluster-runner/scripts/_remote-common.sh"

use() {  # <node> : point the shared library at one GPU node
  case "$1" in
    v100) RN_LIBDIR="$SKILLS/gpu-server-runner/scripts";   . "$RN_LIBDIR/_node.sh" ;;
    h100) RN_LIBDIR="$SKILLS/h100-cluster-runner/scripts"; . "$RN_LIBDIR/_node.sh" ;;
    *) echo "unknown server '$1' (v100|h100)" >&2; exit 1 ;;
  esac
  rn_init || exit 1
}

pull() {  # <node> : results/<node>/<exp>/{summary.json,rounds.jsonl,config.json}
  # smoke (r3) and validation runs stay on the node. NOTE: rn_init reads RN_EXCLUDE, so it
  # must be exported BEFORE the library is pointed at the node (use -> rn_init).
  export RN_EXCLUDE='*_r3 *_v[0-9]*'
  use "$1"
  local stage="$LOCAL_ROOT/_stage" dest="$LOCAL_ROOT/$1" d
  rm -rf -- "$stage"; mkdir -p -- "$stage"
  # rn_pull_dir keeps the remote directory name (<stage>/trustlens_results/<exp>): lay the
  # runs out directly under results/<node>/ and remove the staging directory afterwards.
  rn_pull_dir "$REMOTE_DIR" "$stage" || { rm -rf -- "$stage"; exit 1; }
  mkdir -p -- "$dest"
  for d in "$stage/trustlens_results"/*/; do
    [ -d "$d" ] && cp -a -- "$d" "$dest/"
  done
  rm -rf -- "$stage"
  echo "pulled $1 -> $dest : $(find "$dest" -name summary.json | wc -l | tr -d ' ') runs"
}

relay() {  # <src> <dst> : move finished off-loaded runs between nodes (when a suite is split)
  local SRC="${1:?src}" DST="${2:?dst}"
  # finished runs of the off-loaded suites on the source node (the remote shell expands this)
  local find_cmd="cd $REMOTE_DIR && for d in *; do case \"\$d\" in *_dyn20-35|cifar10_dba_a0.5_m20_*) ;; *) continue;; esac; case \"\$d\" in *_v*|*_r3*) continue;; esac; [ -e \"\$d/summary.json\" ] && echo \"\$d\"; done | tar -czf - -T -"
  use "$SRC"
  local stage="$LOCAL_ROOT/_relay_$SRC"; rm -rf -- "$stage"; mkdir -p -- "$stage"
  rn_pull_stream "$find_cmd" | tar -xzf - -C "$stage"       # stdout carries the stream (library helper)
  local n; n="$(find "$stage" -name summary.json 2>/dev/null | wc -l | tr -d ' ')"
  echo "[$SRC -> $DST] staged $n finished runs on $SRC"
  [ "$n" -gt 0 ] || { rm -rf -- "$stage"; return 0; }
  use "$DST"
  # ONE ssh lists what already exists on the destination: a directory present in ANY state
  # (even a run still in progress) is left untouched -- overwriting a directory that another
  # process is writing would corrupt it.
  local names existing
  names="$(ls -1 "$stage")"
  existing="$(rn_ssh "cd $REMOTE_DIR && for d in $(printf '%s\n' "$names" | tr '\n' ' '); do [ -d \"\$d\" ] && echo \"\$d\"; done")"
  local todo=() d
  while IFS= read -r d; do
    [ -n "$d" ] || continue
    grep -qxF "$d" <<< "$existing" || todo+=("$d")
  done <<< "$names"
  echo "already on $DST: $(printf '%s\n' "$existing" | grep -c .)   to push: ${#todo[@]}"
  [ "${#todo[@]}" -gt 0 ] || { rm -rf -- "$stage"; return 0; }
  # ONE tar stream with all missing dirs; stdin of this ssh is the pipe (rn_push_stream)
  if ! tar -C "$stage" -czf - -- "${todo[@]}" | rn_push_stream "tar -C '$REMOTE_DIR' -xzf -"; then
    echo "relay [$SRC -> $DST]: push FAILED" >&2; rm -rf -- "$stage"; return 1
  fi
  # integrity check: every pushed dir must have summary.json and the expected record count
  local verify want st ln bad=0 ok=0
  verify="$(rn_ssh "cd $REMOTE_DIR && for d in $(printf '%s\n' "${todo[@]}" | tr '\n' ' '); do printf '%s %s %s\n' \"\$d\" \"\$([ -e \"\$d/summary.json\" ] && echo S || echo -)\" \"\$(wc -l < \"\$d/rounds.jsonl\" 2>/dev/null || echo 0)\"; done")"
  while IFS=' ' read -r d st ln; do
    [ -n "$d" ] || continue
    want="$(wc -l < "$stage/$d/rounds.jsonl" | tr -d ' ')"
    if [ "$st" = "S" ] && [ "$ln" = "$want" ]; then ok=$((ok+1)); else bad=$((bad+1)); echo "  push incomplete: $d ($st, $ln/$want)"; fi
  done <<< "$verify"
  echo "relay [$SRC -> $DST]: pushed_ok=$ok failed=$bad"
  rm -rf -- "$stage"
  [ "$bad" -eq 0 ]
}

artifacts() {  # <node> : generated figures/tables/numbers.tex + aggregate.json
  use "$1"
  local tmp="$LOCAL_ROOT/_artifacts_tmp"
  rm -rf -- "$tmp"; mkdir -p -- "$PAPER/figures" "$PAPER/tables" "$ANALYSIS" "$tmp"
  rn_pull_dir projects/paper "$tmp" >/dev/null || { rm -rf -- "$tmp"; exit 1; }
  rn_pull_dir projects/trustlens_fl/analysis "$tmp" >/dev/null || { rm -rf -- "$tmp"; exit 1; }
  cp -a -- "$tmp/paper/figures/." "$PAPER/figures/"
  cp -a -- "$tmp/paper/tables/." "$PAPER/tables/"
  cp -- "$tmp/paper/numbers.tex" "$PAPER/numbers.tex"
  cp -- "$tmp/analysis/aggregate.json" "$ANALYSIS/aggregate.json"
  rm -rf -- "$tmp"
  echo "artifacts pulled: $(ls "$PAPER/figures" | wc -l | tr -d ' ') figures, $(ls "$PAPER/tables" | wc -l | tr -d ' ') tables, numbers.tex + aggregate.json"
}

case "${1:-}" in
  pull)      pull "${2:?node}" ;;
  relay)     relay "${2:?src}" "${3:?dst}" ;;
  artifacts) artifacts "${2:?node}" ;;
  *) echo "usage: sync_results.sh pull v100|h100 | relay <src> <dst> | artifacts <node>" >&2; exit 1 ;;
esac
