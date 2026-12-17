# t1 trên A40 (16/12/2026) và so sánh với t0

- t1: SciVer gốc ở temperature 1.0, seed mặc định của vLLM 0.9.0.1 (log ghi seed=0), không ghim model, lô 50
  (runpod/run_chunked.py). 1.000 claim val, chạy 16/12 09:05–09:46 UTC (41 phút), RAM Pod tối đa 31,8/50 GB.
- File câu trả lời `responses/Qwen2.5-VL-7B-Instruct.json` được ghép trên PC từ 20 file `chunks/` (kết nối scp bị
  ngắt trước khi tải xong file gộp trên Pod). Thứ tự claim đã kiểm khớp valset 1.000/1.000. Accuracy cách chấm gốc
  tính lại = 57,4, khớp acc_evaluation.py trên Pod.

## Accuracy (gốc / chặt v2)

| Lần chạy | Gốc | Chặt v2 |
|---|---|---|
| A40 t0 | 61,3 | 61,2 |
| A40 t1 | 57,4 | 56,1 |
| Nhà t0 (Original T=0) | 61,4 | 61,3 |
| Nhà t1 (E0) | 54,8 | 54,4 |

A40 t1 theo loại (gốc): direct 61,7; parallel 51,0; sequential 53,0; analytical 63,7.

## So sánh từng claim (McNemar chính xác, hai phía)

| Cặp | Cách chấm | Chỉ A đúng | Chỉ B đúng | Chênh | p | Trùng kết luận (chặt) |
|---|---|---|---|---|---|---|
| A40 t0 vs A40 t1 (cùng máy, so sánh chính) | gốc | 211 | 172 | +3,9 | 0,052 | 60,7% |
| | chặt | 217 | 166 | +5,1 | 0,011 | |
| A40 t1 vs nhà t1 (T=1, hai máy) | gốc | 218 | 192 | +2,6 | 0,22 | 57,2% |
| | chặt | 213 | 196 | +1,7 | 0,43 | |
| A40 t0 vs nhà t0 (T=0, hai máy) | gốc | 90 | 91 | −0,1 | 1,0 | 82,0% |
| | chặt | 89 | 90 | −0,1 | 1,0 | |

## Cách đọc (chưa kết luận cuối)

- Trên cùng máy A40, temperature 0 cao hơn temperature 1 khoảng 4–5 điểm. Với cách chấm gốc, p = 0,052, **chưa đạt
  ngưỡng 0,05**; với cách chấm chặt, p = 0,011. Ở máy nhà, chênh 6,6 điểm, p ≈ 0,0007.
- Hai lần temperature 1 (hai máy) cho 57,4 và 54,8, chỉ trùng kết luận 57,2% claim. Hai lần temperature 0 (hai máy)
  cho 61,3 và 61,4, trùng 82,0%. Tức là temperature 1 dao động nhiều hơn rõ rệt, ở cả accuracy lẫn từng claim.
- Hệ quả: mức tăng nhờ temperature 0 phụ thuộc vào lần chạy temperature 1 đem ra so. Một lần t1 không đủ để báo
  con số chênh lệch. Cần các lần t1_s1, t1_s2 (đang chạy) để so t0 với trung bình và khoảng dao động của t1.
- Lưu ý: so sánh khác máy (dòng 2, 3) gộp cả khác biệt về máy, phiên bản vLLM, offload; chỉ để tham khảo.

Script: scratchpad `cmp_t0_t1.py` (dùng `src/scoring.py` của capstone-sciver trong WSL).

## Cập nhật: thêm t1_s1 (seed 1), 16/12/2026

t1_s1 chạy 16/12 10:02–10:42 UTC (40 phút), cùng thiết lập t1, chỉ đặt seed=1. File ở `outputs/runpod_a40_t1_s1/`.

| Lần (A40) | Gốc | Chặt v2 | Đoán yes | Đúng Entailed (505) | Đúng Refuted (495) | Không đọc được KL |
|---|---|---|---|---|---|---|
| t0 | 61,3 | 61,2 | 606 | 71,7 | 50,7 | 1 |
| t1 (seed 0) | 57,4 | 56,1 | 539 | 61,2 | 53,5 | 22 |
| t1_s1 (seed 1) | 56,3 | 55,0 | 558 | 62,0 | 50,5 | 30 |

| So sánh | Cách chấm | Chỉ t0 đúng / chỉ t1 đúng | Chênh | McNemar p |
|---|---|---|---|---|
| t0 vs t1 | gốc | 211 / 172 | +3,9 | 0,052 |
| t0 vs t1 | chặt | 217 / 166 | +5,1 | 0,011 |
| t0 vs t1_s1 | gốc | 213 / 163 | +5,0 | 0,011 |
| t0 vs t1_s1 | chặt | 224 / 162 | +6,2 | 0,0019 |

- Hai lần T=1 trên cùng máy: 57,4 và 56,3 (trung bình 56,8); trùng kết luận 58,7% claim. Hai lần T=1 khác máy trùng
  57,2%, tức chênh lệch giữa các lần T=1 chủ yếu do bốc ngẫu nhiên, không phải do máy.
- t0 cao hơn trung bình T=1 khoảng 4,5 điểm. 1 trong 2 so sánh theo cách chấm gốc đạt p < 0,05.
- Lặp lại ở cả hai lần: mức tăng của t0 nằm ở claim Entailed (+9,7 đến +10,5 điểm); ở claim Refuted, t0 ngang hoặc
  thấp hơn. t0 đoán "yes" nhiều hơn (606 so với 539–558). T=1 có 22–30 câu trả lời không đọc được kết luận, t0 có 1.
- Chờ t1_s2 để có 3 lần T=1 và so với bỏ phiếu đa số.

## Cập nhật: thêm t1_s2 (seed 2), đủ 3 lần T=1

t1_s2 chạy 16/12 10:42–11:24 UTC (42 phút), seed=2; Pod tự xóa sau hàng đợi (runpod/run_queue.sh, AUTO_STOP=1).
File tải về bằng một Pod tạm gắn cùng ổ mạng: `outputs/runpod_a40_t1_s2/`.

| Lần (A40) | Gốc | Chặt v2 | Đoán yes | Đúng Entailed | Đúng Refuted | Không đọc được KL |
|---|---|---|---|---|---|---|
| t0 | 61,3 | 61,2 | 606 | 71,7 | 50,7 | 1 |
| t1 (seed 0) | 57,4 | 56,1 | 539 | 61,2 | 53,5 | 22 |
| t1_s1 (seed 1) | 56,3 | 55,0 | 558 | 62,0 | 50,5 | 30 |
| t1_s2 (seed 2) | 56,1 | 54,8 | 548 | 60,8 | 51,3 | 27 |
| Bỏ phiếu đa số 3 lần T=1 | 57,6 | 56,5 | | | | |

| t0 so với | Gốc: chỉ t0 đúng / chỉ kia đúng, chênh, p | Chặt: chênh, p |
|---|---|---|
| t1 | 211/172, +3,9, p = 0,052 | +5,1, p = 0,011 |
| t1_s1 | 213/163, +5,0, p = 0,011 | +6,2, p = 0,0019 |
| t1_s2 | 216/164, +5,2, p = 0,0088 | +6,4, p = 0,0011 |
| Bỏ phiếu đa số 3 lần T=1 | 188/151, +3,7, p = 0,050 | 192/145, +4,7, p = 0,012 |

- 3 lần T=1: 57,4 / 56,3 / 56,1, trung bình 56,6. t0 cao hơn trung bình 4,7 điểm và cao hơn cả lần T=1 tốt nhất.
  Theo cách chấm gốc, 2/3 so sánh với từng lần đạt p < 0,05; theo cách chấm chặt, cả 3 đạt.
- Trùng kết luận giữa hai lần T=1 bất kỳ: 55,9–58,7%. Chỉ 37,7% claim giữ nguyên kết luận ở cả 3 lần T=1.
  t0 trùng với từng lần T=1 khoảng 60–62%.
- Bỏ phiếu đa số 3 lần T=1 (57,6) vẫn thấp hơn t0 (61,3), tốn gấp 3 lần chạy.
- Độ lệch về "yes" lặp lại cả 3 lần: t0 đúng ở Entailed hơn T=1 khoảng 10–11 điểm, ở Refuted thì ngang hoặc thấp hơn
  (50,7 so với 50,5–53,5). Cần phân tích riêng trước khi viết là "suy luận tốt hơn".
- T=1 có 22–30 câu trả lời không đọc được kết luận (cách chấm chặt tính sai); t0 có 1.
