#!/usr/bin/env bash
# Chờ một tập (val/test) của E0 xong, hoặc tiến trình dừng, hoặc treo (progress.log không đổi > 2 giờ).
SPLIT=${1:-val}
cd ~/capstone-sciver/outputs/e0_qwen7b || exit 1
while true; do
  sleep 300
  if [ -f "$SPLIT/Qwen2.5-VL-7B-Instruct.json" ]; then echo "${SPLIT}_DONE"; break; fi
  if ! pgrep -f src/run_full >/dev/null; then sleep 60; pgrep -f src/run_full >/dev/null || { echo RUN_GONE; break; }; fi
  if [ -f "$SPLIT/progress.log" ]; then
    age=$(( $(date +%s) - $(stat -c %Y "$SPLIT/progress.log") ))
    if [ "$age" -gt 7200 ]; then echo "STALL $age"; break; fi
  fi
done
tail -4 "$SPLIT/progress.log"
tail -12 STATUS.txt
