# Chẩn đoán parity X1 (09/12/2026)

Parity của Vương (bước 4b, code 509f52f) cho IMG (pipeline) vs Original T=0 (Table 4) trùng kết luận 15/20 = 75% < ngưỡng 0,95.
Để biết lệch do code hay do nhiễu, chạy lại **chính code SciVer gốc** (src/run_full.py, cùng tham số Table 4, T=0) trên đúng 20 claim đó.

| So sánh (20 claim) | Trùng kết luận (v2 và cách chấm gốc như nhau) |
|---|---|
| Original (Table 4) vs Original (chạy lại, cùng code) | **17/20** |
| Original (Table 4) vs IMG (pipeline Vương) | 15/20 |
| Original (chạy lại) vs IMG (pipeline Vương) | **18/20** |

- Câu trả lời giống hệt từng ký tự giữa 2 lần chạy cùng code: 0/20; điểm bắt đầu lệch ở ký tự 45–1803 (giống khoảng 45–1542 của IMG).
- Accuracy (v2) trên 20 claim: Original T4 13/20, Original chạy lại 14/20, IMG 14/20.
- Claim lệch Orig-vs-Orig: 104, 658, 683 (cả 3 đều nằm trong 5 claim lệch của IMG).

**Kết luận:** T=0 trên máy này (vLLM 0.10.2, bf16, cpu_offload 7 GB, lô khác nhau) không tất định; chính code gốc chạy 2 lần chỉ trùng 85%.
Pipeline IMG trùng với một lần chạy gốc 90%, nằm trong mức nhiễu → không có bằng chứng lệch code. Ngưỡng 0,95 không đạt được kể cả với code gốc,
nên cần đổi tiêu chí (vd so với sàn nhiễu, hoặc dựa vào parity-check CPU: prompt chữ 291/291, ảnh từng byte 291/291).

Tệp: parity20_valset.json (20 claim, có claim_id), Qwen2.5-VL-7B-Instruct.json (đầu ra chạy lại), progress.log, run_meta.json.
Job: wsl_setup/job_noise_orig20.sh; so sánh: wsl_setup/x1_noise_cmp.py.
