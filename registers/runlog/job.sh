#!/usr/bin/env bash
# Body of one run-log job; started by run.sh inside its own systemd unit. args: LOGDIR NAME CMD AFTER
D="$1"; NAME="$2"; CMD="$3"; AFTER="$4"; J="$D/jobs/$NAME"
ev() { printf "%s\t%s\t%s\t%s\n" "$(date "+%F %T")" "$NAME" "$1" "$2" >> "$D/events.tsv"; }
if [ -n "$AFTER" ]; then
  printf "WAITING\t%s\t%s\t%s\n" "$$" "$(date "+%F %T")" "$AFTER" > "$J.status"; ev WAITING "after $AFTER"
  until grep -q "^DONE" "$D/jobs/$AFTER.status" 2>/dev/null; do
    if grep -q "^FAILED\|^DIED\|^SKIPPED" "$D/jobs/$AFTER.status" 2>/dev/null; then
      printf "SKIPPED\t%s\t%s\t%s did not finish\n" "$$" "$(date "+%F %T")" "$AFTER" > "$J.status"; ev SKIPPED "$AFTER did not finish"; exit 1; fi
    sleep 20; done
fi
printf "RUNNING\t%s\t%s\n" "$$" "$(date "+%F %T")" > "$J.status"; ev START "$CMD"
bash -c "$CMD" > "$J.out" 2>&1; rc=$?
if [ $rc -eq 0 ]; then printf "DONE\t%s\t%s\t0\n" "$$" "$(date "+%F %T")" > "$J.status"; ev DONE "exit 0"
else printf "FAILED\t%s\t%s\t%s\n" "$$" "$(date "+%F %T")" "$rc" > "$J.status"; ev FAILED "exit $rc: $(grep -v _ARRAY_API "$J.out" | tail -1 | cut -c1-150)"; fi
