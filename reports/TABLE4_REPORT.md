# Table 4 trên máy Khoa (11/2026): đã chạy gì, kết quả ra sao

Thư mục này chỉ chứa **log và trạng thái** (đã che tên người dùng/máy). Đầu ra của mô hình (câu trả lời Qwen,
`done_items/`, `chunks/`) không commit theo quy ước repo; cần thì hỏi Khoa để lấy file.

Cập nhật lần cuối: **01/12/2026 10:30**. Cả hai dòng đã **xong** (A xong 01/12 04:09).

**Tóm tắt:** Original (t0) đạt 61,4 với cách chấm gốc. A (thêm 5 khối BM25) đạt 60,5. Chênh −0,9 điểm,
khoảng tin cậy 95% là [−4,2; +2,4] và McNemar p ≈ 0,6, tức **không có khác biệt có ý nghĩa**. Truy xuất kiểu
SciVer không giúp Qwen-7B (mục 4).

## 1. Thiết lập

- Khuôn Table 4 (mục 4.4 paper SciVer): **đầu vào gốc của SciVer + 5 khối bằng chứng tìm thêm**, toàn bộ
  1.000 claim validation. Xem `docs/DEVIATIONS.md` (repo sciver_pilot của nhóm), mục "Khuôn Table 4", cho mọi khác biệt với paper.
- Mô hình: Qwen2.5-VL-7B-Instruct, vLLM 0.10.2 + torch 2.8.0+cu128, WSL2 Ubuntu 22.04, RTX 5070 Ti 16 GB.
  `cpu_offload_gb 7`, `max_model_len 45056`, `gpu_memory_utilization 0.86`, `max_num_seqs 16`.
- Sinh: **temperature 0**, `max_tokens 10240`, prompt CoT gốc (`COT_PROMPT`), SciVer commit `0a97282`.
- Chạy bằng code gốc SciVer qua `src/run_full.py` (gọi đúng `generate_response`; khối tìm
  thêm được nối vào cuối `Context`). Lệnh: `wsl_setup/run_table4.sh <run_dir> original A_SD_bm25`.
- Khối tìm thêm của dòng A: kho **SD** (đoạn văn + caption + mô tả do Qwen viết), BM25, top-5 cha,
  run truy xuất `20261128_table4_retrieval_validation_145bb6c6` (đã gộp #12, #13).

| Dòng | Đầu vào | Trạng thái |
|---|---|---|
| Original | như code gốc SciVer | **xong** 30/11 04:20 |
| A_SD_bm25 | Original + 5 khối BM25 kiểu SciVer | **xong** 01/12 04:09 |
| B, C (G1 theo hàng, hybrid) | — | **không chạy**: Recall@5 không hơn A (mục 2) |

## 2. Truy xuất (CPU, 1.000 claim val) — `results/retrieval/`

Recall@5 theo cha (đoạn/bảng/biểu đồ), loại trùng; `retrieval_metrics_20261128_145bb6c6.json` là bản dùng cho dòng A.

| Kho / cách | Recall@5 | Hit@5 | VisualComplete@5 | MRR |
|---|---|---|---|---|
| SD_bm25 | 79,6 | 98,2 | 76,4 | 87,6 |
| G1_bm25 | 79,6 | 98,6 | 75,0 | 87,6 |
| G1_hybrid | 75,5 | 98,3 | 66,5 | 85,3 |

Paired bootstrap (run 19/11): G1_bm25 − SD_bm25 = +0,2 [−0,7; +1,2], không ý nghĩa; hybrid kém hơn BM25
~3–4 điểm (p < 0,001). Định nghĩa Recall@5 của nhóm khác paper nên **không so trực tiếp với 74,3 của paper**.

## 3. Original (temperature 0) — `results/table4_qwen7b_t0/original/score.txt`

| Loại | n | Gốc | Chặt v2 |
|---|---|---|---|
| direct | 248 | 66,5 | 66,5 |
| parallel | 245 | 53,1 | 53,1 |
| sequential | 251 | 62,5 | 62,2 |
| analytical | 256 | 63,3 | 63,3 |
| **Tổng** | 1.000 | **61,4** | **61,3** |

So với E0 (cùng mọi thứ, temperature 1.0, val 54,8 cách chấm gốc): +6,6 điểm. McNemar theo từng claim:
216 Original đúng/E0 sai, 150 ngược lại, **p ≈ 0,0007**. Cả hai nhãn đều tăng (Entailed 60,8 → 70,9;
Refuted 48,7 → 51,7). Không đọc được kết luận: 2–3/1.000.

## 4. A_SD_bm25 (temperature 0) và so với Original

Số liệu ở `results/table4_qwen7b_t0/A_SD_bm25/score.txt`.

| Loại | n | Original gốc | A gốc | Original chặt v2 | A chặt v2 | A − Original (v2) |
|---|---|---|---|---|---|---|
| direct | 248 | 66,5 | 67,7 | 66,5 | 68,1 | +1,6 |
| parallel | 245 | 53,1 | 53,9 | 53,1 | 53,9 | +0,8 |
| sequential | 251 | 62,5 | 57,0 | 62,2 | 57,0 | **−5,2** |
| analytical | 256 | 63,3 | 63,3 | 63,3 | 63,7 | +0,4 |
| **Tổng** | 1.000 | **61,4** | **60,5** | **61,3** | **60,7** | −0,6 |

Kiểm định theo từng claim, ghép cặp trên cùng 1.000 claim:

| Cách chấm | A − Original | Khoảng tin cậy 95% (bootstrap) | Chỉ A đúng / chỉ Original đúng | McNemar p |
|---|---|---|---|---|
| Gốc | −0,9 | [−4,2; +2,4] | 139 / 148 | ≈ 0,64 |
| Chặt v2 | −0,6 | [−3,9; +2,7] | 141 / 147 | ≈ 0,77 |

Bỏ claim 594 (bị `run_error` ở Original) thì kết luận không đổi.

Cách đọc kết quả:
- Thêm bằng chứng tìm bằng BM25 **không cải thiện** Qwen2.5-VL-7B. Paper báo mô hình lớn (GPT-4o-mini,
  Qwen-72B) tăng khoảng 1–2 điểm, nhưng số đó đo bằng retriever và cách cài khác nên chỉ để tham chiếu.
- Loại **sequential** giảm 5,2 điểm. Một khả năng là prompt dài hơn làm mô hình 7B rối ở suy luận nhiều bước.
  Mục này chưa kiểm định riêng, cỡ mẫu chỉ 251.
- Hệ quả: cải tiến phía truy xuất khó tạo ra mức tăng accuracy; nên ưu tiên phía suy luận (Program-of-Thought).

## 5. Sự cố khi chạy (chi tiết trong `logs/wsl/` và `results/table4_qwen7b_t0/*/crash_state.json`)

- `CUDA driver error: device not ready` lặp lại ~1–2 giờ/lần (Original: ~20 lần; A: 13 lần, 14 lần khởi động).
  GPU mát (~50 °C), không phải quá nhiệt. Code tự khởi động lại engine; lô sập chạy lại theo nhóm nhỏ dần.
- 29/11: `run_full.py` thêm lưu từng mẫu (`done_items/`) — trước đó mỗi lần sập phải làm lại cả lô
  (lô 12 của Original mất ~12 giờ). Script chạy lại nâng từ 15 lên 40 lần/dòng, log có nhãn theo lần khởi động.
- Original: val idx **594** làm sập engine kể cả khi chạy riêng (2 lần) → `run_error`, tính sai.
  Dòng A chạy được mẫu này.
- 1 câu trả lời của Original lặp tới `max_tokens` (~47k ký tự).
- RAM: tiến trình vLLM giữ thêm ~1 GB sau mỗi lô (WSL 24 GB, swap 16 GB); không gây lỗi.

## 6. File

- `results/table4_qwen7b_t0/STATUS.txt`: nhật ký từng lần chạy của cả hai dòng.
- `results/table4_qwen7b_t0/original/`, `.../A_SD_bm25/`: `score.txt`, `run_meta.json`, `progress.log`, `crash_state.json`.
- `logs/wsl/`: log vLLM từng lần chạy (`table4_original_attempt*.log` = lần khởi động 28/11;
  `table4_*_1130_0154_attempt*.log` = khởi động lại 30/11 01:54), đã bỏ thanh tiến độ tqdm.
- `logs/launcher/`: log của PowerShell khởi động job (thiếu "KẾT THÚC" = launcher bị tắt).
- `results/retrieval/`: chỉ số truy xuất hai run 19/11 và 28/11.
