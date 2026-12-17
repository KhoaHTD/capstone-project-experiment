# t0 trên A40 so với Original T=0 máy nhà (16/12/2026)

- A40 (Runpod CA-MTL-1), vLLM 0.9.0.1, torch 2.7.0, chạy theo lô 50 (runpod/run_chunked.py), 1.000 claim val,
  temperature 0, ghim model cc594898. Chạy 16/12 08:13–09:00 UTC, 50 phút. RAM Pod tối đa ghi nhận 32,0/50 GB.
- Máy nhà: RTX 5070 Ti, vLLM 0.10.2, cpu_offload 7 GB, lô 50 (`outputs/per_claim/val_original_t0.csv`).
- Thứ tự và nội dung 1.000 claim khớp 100%.

| Cách chấm | A40 | Nhà | Chỉ A40 đúng | Chỉ nhà đúng | McNemar p |
|---|---|---|---|---|---|
| Gốc | 61,3 | 61,4 | 90 | 91 | 1,00 |
| Chặt v2 | 61,2 | 61,3 | 89 | 90 | 1,00 |

- Kết luận (chặt v2) trùng ở **820/1.000 claim (82,0%)**. Theo loại: direct 212/248, sequential 209/251,
  analytical 204/256, parallel 195/245.
- Như vậy accuracy tổng gần như không đổi, nhưng khoảng 18% claim đổi kết luận dù cùng temperature 0. Hai phía
  khác nhau ở phiên bản vLLM, cách nạp mô hình (offload), GPU và cách xếp lô. Ở máy nhà, chạy lại T=0 trên 20 claim
  trùng 17/20, cùng mức.
- Tham khảo (khác máy, không dùng làm so sánh chính): A40 t0 so với E0 T=1 máy nhà (54,8): 209 chỉ t0 đúng,
  144 chỉ T=1 đúng, p ≈ 0,0006. So sánh chính t0 với t1 sẽ làm trên cùng máy A40.
- Khác: không đọc được kết luận A40 1 / nhà 2; câu trả lời > 30k ký tự A40 2 / nhà 1; độ dài trung vị 1.906 / 1.913
  ký tự; dự đoán "yes" 603 / 593. Accuracy theo nhãn (gốc): Entailed 71,7 / 70,9; Refuted 50,7 / 51,7.

Script so sánh: scratchpad `cmp_a40_home.py` (dùng `src/scoring.py` của repo capstone-sciver trong WSL).
