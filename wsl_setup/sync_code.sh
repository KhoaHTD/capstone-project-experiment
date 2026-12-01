#!/usr/bin/env bash
# Chép code từ D:\FPTU\Capstone\test sang ~/capstone-sciver (bỏ ký tự CRLF của Windows).
set -euo pipefail
SRC=/mnt/d/FPTU/Capstone/test
DST=~/capstone-sciver
for f in scripts/00_check_data.py src/sciver_compat.py src/run_vllm_patched.py src/score.py src/scoring.py src/run_full.py; do
  mkdir -p "$DST/$(dirname "$f")"
  tr -d '\r' < "$SRC/$f" > "$DST/$f"
done
echo "Đã đồng bộ code."
