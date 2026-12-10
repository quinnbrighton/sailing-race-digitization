#!/usr/bin/env bash
# Run a long job in its own systemd user unit, recorded in the run log so it can be checked after any disconnect.
#   usage: runlog/run.sh NAME "command ..." [after NAME2]     (after: start only once job NAME2 has ended DONE)
#   status: runlog/status.sh      stop: systemctl --user stop rl-NAME      history: runlog/events.tsv
# Why a unit and not nohup/setsid: on 2026-12-09 10:36 systemd-oomd killed the whole terminal scope (Claude Code and 190
# processes) for memory pressure (>50% stalled for 20 s) caused by a flow-cache build; setsid jobs share the terminal's
# cgroup and died with it. In its own unit a job is what oomd kills instead, and the terminal survives.
set -u
D="$(cd "$(dirname "$0")" && pwd)"; NAME="$1"; CMD="$2"; AFTER="${4:-}"
mkdir -p "$D/jobs"; J="$D/jobs/$NAME"
if systemctl --user is-active --quiet "rl-$NAME"; then echo "job $NAME is already running"; exit 1; fi
printf '%s\n' "cd $PWD" "$CMD" > "$J.cmd"
ENVS=(); for v in PATH HOME CONDA_PREFIX LD_LIBRARY_PATH PYTHONPATH CUDA_VISIBLE_DEVICES DET_SCORE DET_MINW MIN_TRACK; do [ -n "${!v:-}" ] && ENVS+=("--setenv=$v=${!v}"); done
systemctl --user reset-failed "rl-$NAME" 2>/dev/null
systemd-run --user --quiet --collect --unit="rl-$NAME" --same-dir "${ENVS[@]}" /bin/bash "$D/job.sh" "$D" "$NAME" "$CMD" "$AFTER" \
  || { echo "could not start unit rl-$NAME"; exit 1; }
echo "started $NAME  (unit rl-$NAME, output: $J.out)"
