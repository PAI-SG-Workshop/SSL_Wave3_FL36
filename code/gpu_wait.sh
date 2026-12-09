#!/usr/bin/env bash
# gpu_wait.sh <est_min> - put in front of every Wave 3 GPU job (12-10 fix: on 12-09 a VLA run took 7.4 GB while the
# queue went on, and 20 jobs failed with CUDA out of memory in 20 s each).
#   cd ~/SSL_Wave3/code && bash ~/SSL_Wave3/gpu_wait.sh 44 && python ...
# - GPU free now (no compute process): return at once.
# - GPU busy (e.g. VLA): wait; start only after the GPU has been free for 3 checks in a row (3 min), so that a
#   follow-up VLA job that starts right after the previous one is not run over. One job at a time.
# - Exit 75 (job marked FAIL "gpu_wait: cutoff") if, while waiting, the job could no longer end before $CUTOFF
#   (CUTOFF comes from the queue runner's environment).
set -u
SLEEP="${GPU_WAIT_SLEEP:-60}"; est="${1:-0}"; LOG="$HOME/SSL_Wave3/logs/wait.log"
say() { echo "$(date '+%F %T')  gpu_wait: $*" | tee -a "$LOG"; }
busy() { nvidia-smi --query-compute-apps=pid --format=csv,noheader 2>/dev/null | grep -c . ; }
[ "$(busy)" -eq 0 ] && exit 0
first=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader | head -1 | xargs)
say "GPU busy (pid $first: $(ps -o args= -p "$first" 2>/dev/null | cut -c1-80)) - waiting, job needs ~${est} min"
free=0; n=0
while :; do
  sleep "$SLEEP"; n=$((n+1))
  if [ "$(busy)" -eq 0 ]; then free=$((free+1)); else free=0; fi
  if [ "$free" -ge 3 ]; then say "GPU free for 3 min after ${n} min of waiting - starting"; exit 0; fi
  if [ -n "${CUTOFF:-}" ] && [ $(( $(date +%s) + est * 60 )) -gt "$(date -d "$CUTOFF" +%s)" ]; then
    say "cutoff $CUTOFF: ~${est} min would no longer fit - giving up"; exit 75
  fi
  [ $((n % 30)) -eq 0 ] && say "still waiting (${n} min), $(nvidia-smi --query-gpu=temperature.gpu,memory.used --format=csv,noheader)"
done
