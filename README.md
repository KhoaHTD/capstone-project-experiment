# capstone-project-experiment

Code và log thực nghiệm SciVer chạy trên máy của Khoa (Windows 11 + WSL2 Ubuntu 22.04, RTX 5070 Ti 16 GB).
Mô hình là Qwen2.5-VL-7B-Instruct, chạy bằng vLLM 0.10.2 và torch 2.8.0+cu128. Code gốc là SciVer commit `0a97282`.

## Kết quả chính (validation 1.000 claim, trừ khi ghi khác)

| Lần chạy | Temperature | Chấm gốc | Chấm chặt | Báo cáo |
|---|---|---|---|---|
| E0 val | 1.0 | 54,8 | 51,7 | `reports/E0_REPORT.md` |
| E0 test (2.000 claim) | 1.0 | 57,4 | 54,1 | `reports/E0_REPORT.md` |
| Table 4, Original | 0 | 61,4 | 61,3 (v2) | `reports/TABLE4_REPORT.md` |
| Table 4, A (Original + 5 khối BM25) | 0 | 60,5 | 60,7 (v2) | `reports/TABLE4_REPORT.md` |

- So với Original, A kém 0,9 điểm, khoảng tin cậy 95% là [−4,2; +2,4] và McNemar p ≈ 0,64. Hai dòng **không khác nhau có ý nghĩa**.
- So với E0 val, Original hơn 6,6 điểm với McNemar p ≈ 0,0007. Chỉ khác temperature.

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

Phần **không** đưa lên: dữ liệu SciVer, câu trả lời thô của mô hình (`Qwen2.5-VL-7B-Instruct.json`, `chunks/`, `done_items/`) và code pipeline truy xuất (repo sciver_pilot riêng).
Đường dẫn trong log đã đổi `/home/<user>` thành `~`. Tên máy cũng đã được che.
