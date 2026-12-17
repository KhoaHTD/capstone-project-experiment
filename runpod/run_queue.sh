#!/usr/bin/env bash
# Chạy nối đuôi các lần t1 lặp lại trên Pod, mỗi lần qua run_baseline.sh (kết quả ở /workspace/results/<RUN>/).
#   bash /workspace/run_queue.sh                 t1_s1 rồi t1_s2, xong thì để Pod chạy (phải tự tắt)
#   AUTO_STOP=1 bash /workspace/run_queue.sh     xong thì xóa Pod (chỉ dùng khi đã thử: runpodctl get pod chạy được)
#   RUNS="t1_s3" bash /workspace/run_queue.sh    chọn lần chạy khác
# Lần nào lỗi thì ghi lại rồi chạy lần tiếp theo; các lô đã xong của lần lỗi được giữ, chạy lại đúng RUN đó là làm tiếp.
set -u
LOG=/workspace/results/queue.log
mkdir -p /workspace/results
for R in ${RUNS:-t1_s1 t1_s2}; do
  echo "=== [$(date '+%F %T')] BẮT ĐẦU $R" | tee -a "$LOG"
  if RUN=$R bash /workspace/run_baseline.sh; then
    echo "=== [$(date '+%F %T')] XONG $R" | tee -a "$LOG"
  else
    echo "=== [$(date '+%F %T')] LỖI ở $R, xem /workspace/results/$R/run.log" | tee -a "$LOG"
  fi
done
echo "=== [$(date '+%F %T')] HẾT HÀNG ĐỢI" | tee -a "$LOG"
if [ "${AUTO_STOP:-0}" = 1 ]; then
  echo "Xóa Pod $RUNPOD_POD_ID sau 120 giây. Bấm Ctrl+C để hủy." | tee -a "$LOG"
  sleep 120
  runpodctl remove pod "$RUNPOD_POD_ID" 2>&1 | tee -a "$LOG"
fi
