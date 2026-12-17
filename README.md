# capstone-project-experiment

Code và log thực nghiệm SciVer chạy trên máy của Khoa (Windows 11 + WSL2 Ubuntu 22.04, RTX 5070 Ti 16 GB).
Mô hình là Qwen2.5-VL-7B-Instruct, chạy bằng vLLM 0.10.2 và torch 2.8.0+cu128. Code gốc là SciVer commit `0a97282`.
Từ 16/12/2026 có thêm 4 lượt baseline trên máy thuê Runpod (A40 48 GB, vLLM 0.9.0.1 như paper), xem mục dưới.

## Kết quả chính (validation 1.000 claim, trừ khi ghi khác)

| Lần chạy | Temperature | Chấm gốc | Chấm chặt | Báo cáo |
|---|---|---|---|---|
| E0 val | 1.0 | 54,8 | 51,7 | `reports/E0_REPORT.md` |
| E0 test (2.000 claim) | 1.0 | 57,4 | 54,1 | `reports/E0_REPORT.md` |
| Table 4, Original | 0 | 61,4 | 61,3 (v2) | `reports/TABLE4_REPORT.md` |
| Table 4, A (Original + 5 khối BM25) | 0 | 60,5 | 60,7 (v2) | `reports/TABLE4_REPORT.md` |

- So với Original, A kém 0,9 điểm, khoảng tin cậy 95% là [−4,2; +2,4] và McNemar p ≈ 0,64. Hai dòng **không khác nhau có ý nghĩa**.
- So với E0 val, Original hơn 6,6 điểm với McNemar p ≈ 0,0007. Chỉ khác temperature.

## Baseline SciVer gốc trên máy thuê A40 (16/12/2026, validation 1.000 claim)

vLLM 0.9.0.1, torch 2.7.0, transformers 4.51.3, Runpod A40 48 GB. Gọi đúng `generate_response` của SciVer gốc
(prompt CoT, `max_tokens` 10240), chỉ khác là chạy theo lô 50 claim (`runpod/run_chunked.py`).

| Lượt | Temperature | Seed | Thời gian | Chấm gốc | Chấm chặt v2 |
|---|---|---|---|---|---|
| t0 | 0 | mặc định | 50 phút | 61,3 | 61,2 |
| t1 | 1.0 | mặc định (0) | 41 phút | 57,4 | 56,1 |
| t1_s1 | 1.0 | 1 | 40 phút | 56,3 | 55,0 |
| t1_s2 | 1.0 | 2 | 42 phút | 56,1 | 54,8 |

- t0 so với từng lượt T=1 (chấm chặt): +5,1 / +6,2 / +6,4 điểm, McNemar p = 0,011 / 0,0019 / 0,0011.
  Chấm gốc: +3,9 / +5,0 / +5,2, p = 0,052 / 0,011 / 0,0088. Chi tiết ở `results/runpod_a40/t1/SO_SANH_T0_T1.md`.
- Mức tăng nằm chủ yếu ở claim Entailed; ở Refuted, t0 ngang hoặc thấp hơn. Chưa phân tích nguyên nhân.
- t0 A40 so với Original T=0 máy nhà: 61,3 / 61,4, p = 1,0, nhưng chỉ trùng kết luận 82% claim
  (`results/runpod_a40/t0/SO_SANH_MAY_NHA.md`).

## Thư mục

| Thư mục | Nội dung |
|---|---|
| `src/` | `run_full.py` gọi `generate_response` của SciVer theo lô. Có tự khởi động lại khi engine sập và lưu từng mẫu. `score.py` và `scoring.py` chấm theo 3 cách: gốc (câu trả lời rỗng tính sai, khớp `acc_evaluation.py`), chặt v1, chặt v2. `export_per_claim.py` xuất kết quả từng claim ra CSV. `sciver_compat.py` và `run_vllm_patched.py` vá môi trường để không phải sửa repo gốc. |
| `wsl_setup/` | Script dựng môi trường WSL (01–11) và script chạy E0 và Table 4 (`run_e0.sh`, `run_table4.sh`, `job_table4_orig_A.sh`). |
| `scripts/` | Kiểm tra dữ liệu và phân tích câu trả lời. |
| `results/` | Điểm, cấu hình chạy (`run_meta.json`), tiến độ và trạng thái sập của E0 và Table 4. Có thêm chỉ số truy xuất. |
| `logs/wsl/` | Log vLLM và log dựng môi trường. Đã bỏ thanh tiến độ. |
| `logs/launcher/` | Log của các lệnh PowerShell khởi động job. |
| `reports/` | Báo cáo E0 và Table 4. |
| `runpod/` | Script cài máy thuê (`setup.sh`, file khóa phiên bản), chạy baseline theo lô (`run_baseline.sh`, `run_chunked.py`, `run_queue.sh`), chuyển t0 thành file B0 cho pipeline (`make_b0_from_t0.py`) và hướng dẫn chạy. |
| `results/runpod_a40/` | Điểm (`score.txt`, `acc_evaluation.json`), cấu hình chạy, phiên bản thư viện và ghi chú so sánh của 4 lượt A40. Lượt t1 chỉ tải về được các lô câu trả lời và điểm, không có log và `run_meta.json`. |
| `scripts/runpod/` | Script so sánh từng claim giữa các lượt (McNemar). |
| `logs/runpod/` | Log chạy t0, t1_s1, t1_s2 trên Pod. Đã bỏ thanh tiến độ. |

Phần **không** đưa lên: dữ liệu SciVer, câu trả lời thô của mô hình (`Qwen2.5-VL-7B-Instruct.json`, `chunks/`, `done_items/`) và code pipeline truy xuất (repo sciver_pilot riêng).
Đường dẫn trong log đã đổi `/home/<user>` thành `~`. Tên máy cũng đã được che.
