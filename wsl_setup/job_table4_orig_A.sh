#!/usr/bin/env bash
# Table 4 (Qwen2.5-VL-7B, temperature 0, 1.000 claim val): Original rồi A_SD_bm25.
# Khối top-5 lấy từ run truy xuất dựng lại 28/11 (đã gộp #12/#13 của Vương: bỏ ###reference###).
RUN=$HOME/capstone-sciver/sciverx/runs/20261128_table4_retrieval_validation_145bb6c6
tr -d '\r' < /mnt/d/FPTU/Capstone/test/wsl_setup/run_table4.sh > /tmp/run_table4.sh
bash /tmp/run_table4.sh "$RUN" original A_SD_bm25
