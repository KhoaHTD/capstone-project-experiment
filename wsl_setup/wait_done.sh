#!/usr/bin/env bash
# Chờ run_e0.sh ghi HOÀN TẤT/DỪNG vào STATUS.txt (tối đa ~10 phút) rồi in kết quả.
cd ~/capstone-sciver/outputs/e0_qwen7b || exit 1
for _ in $(seq 1 40); do
  grep -q -e "HOÀN TẤT" -e "DỪNG" STATUS.txt && break
  sleep 15
done
date
tail -14 STATUS.txt
echo ===
cat test/run_meta.json 2>/dev/null | head -20
