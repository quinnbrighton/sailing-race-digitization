#!/usr/bin/env bash
# What is running, waiting, finished, failed, or died (unit gone without writing an end state: oomd, reboot, kill).
D="$(cd "$(dirname "$0")" && pwd)"
printf '%-22s %-8s %-20s %s\n' JOB STATE SINCE "LAST LINE OF OUTPUT"
for s in $(ls -t "$D"/jobs/*.status 2>/dev/null); do
  n=$(basename "$s" .status); IFS=$'\t' read -r st pid t extra < "$s"
  if { [ "$st" = RUNNING ] || [ "$st" = WAITING ]; } && ! systemctl --user is-active --quiet "rl-$n"; then
    st=DIED; printf "DIED\t%s\t%s\tunit gone\n" "$pid" "$(date '+%F %T')" > "$s"
    printf '%s\t%s\tDIED\tunit rl-%s gone without an end state (see: journalctl --user -u rl-%s; journalctl | grep oomd)\n' "$(date '+%F %T')" "$n" "$n" "$n" >> "$D/events.tsv"
  fi
  last=$(grep -v _ARRAY_API "$D/jobs/$n.out" 2>/dev/null | tr '\r' '\n' | grep . | tail -1 | cut -c1-90)
  printf '%-22s %-8s %-20s %s\n' "$n" "$st" "$t" "$last"
done
echo; echo "GPU: $(nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader 2>/dev/null)   disk free: $(df -h / | tail -1 | awk '{print $4}')   memory stall: $(awk '/some/{print $2}' /proc/pressure/memory)   disk stall: $(awk '/some/{print $2}' /proc/pressure/io)"
