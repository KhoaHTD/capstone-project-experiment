# Báo cáo E0: tái lập baseline SciVer với Qwen2.5-VL-7B (chạy local)

- Ngày chạy: 12/11/2026 đến 14/11/2026. Báo cáo viết ngày 14/11/2026.
- Người chạy: Khoa (máy nhà), Claude Code hỗ trợ dựng môi trường và chạy.
- Phạm vi: chỉ E0 không RAG, đúng code và prompt gốc của SciVer, toàn bộ valset (1.000) và testset (2.000).
- Bản này thay cho `SETUP_REPORT.md` trong mẫu ở AGENT_SETUP §12. Nhánh API (GPT-4o-mini) **không chạy**: nhóm quyết định chỉ dùng mô hình local, không trả tiền API.

---

## 1. Kết quả chính

### Testset (2.000 claim)

| Loại claim | n | Chấm gốc (%) | Chấm chặt (%) |
|---|---:|---:|---:|
| direct | 502 | 59,6 | 57,8 |
| parallel | 505 | 55,0 | 50,9 |
| sequential | 499 | 53,3 | 49,7 |
| analytical | 494 | 61,7 | 58,3 |
| **Tổng** | **2.000** | **57,4** | **54,1** |

Cách chấm chặt không đọc được kết luận ở 106/2.000 mẫu.

### Valset (1.000 claim)

| Loại claim | n | Chấm gốc (%) | Chấm chặt (%) |
|---|---:|---:|---:|
| direct | 248 | 62,5 | 59,7 |
| parallel | 245 | 47,8 | 44,9 |
| sequential | 251 | 53,4 | 50,2 |
| analytical | 256 | 55,5 | 52,0 |
| **Tổng** | **1.000** | **54,8** | **51,7** |

Cách chấm chặt không đọc được kết luận ở 62/1.000 mẫu.

### So với paper

| | Paper (Qwen2.5-VL-7B, CoT, test) | Nhóm (E0, test, chấm gốc) | Chênh |
|---|---:|---:|---:|
| Accuracy | 57,6 | **57,4** | −0,2 |

- Khoảng tin cậy 95% (phân phối nhị thức, n = 2.000) của 57,4 là khoảng **55,2–59,6**. Con số 57,6 của paper nằm trong khoảng này, nên **kết quả của paper được tái lập** trên môi trường của nhóm.
- Paper chỉ công bố số của Qwen2.5-VL-7B trên test, không có số trên validation. Vì vậy con số val 54,8 là **mốc riêng của nhóm** cho các thí nghiệm E1–E7.
- Chênh lệch 0,2 điểm nhỏ hơn nhiều so với độ dao động giữa các lần chạy (xem §5.1). Không nên diễn giải nó theo hướng nào.

**Cách chấm.** "Chấm gốc" giống `acc_evaluation.py` của SciVer: câu trả lời chứa chữ "yes" ở bất kỳ đâu thì tính là yes. "Chấm chặt" chỉ đọc kết luận cuối cùng ("final answer is … / Answer: yes|no"), do nhóm viết ở `src/score.py`. Số của paper dùng cách chấm gốc.

---

## 2. Môi trường

| Thành phần | Giá trị |
|---|---|
| Máy | Windows 11 Pro; Intel Core Ultra 5 250K Plus; RAM 32 GB; RTX 5070 Ti 16 GB (Blackwell, sm_120); driver 610.88 |
| WSL | WSL 3.0.5.0, kernel 6.18.58.1; Ubuntu 22.04.5 LTS; đặt tại `D:\WSL\Ubuntu-22.04` |
| `.wslconfig` | memory = 24 GB, swap = 16 GB, processors = 16 |
| Môi trường conda | `sciver-vllm`: Python 3.10.22, vLLM **0.10.2**, torch **2.8.0+cu128** (CUDA 12.8), transformers 4.56.1, xformers 0.0.32.post1, triton 3.4.0 |
| Mã gốc SciVer | `QDRhhhh/SciVer` commit `0a97282dec3f500e0b10d12ea4d3b3eaf19993e3` (24/07/2025), không sửa |
| Mô hình | `Qwen/Qwen2.5-VL-7B-Instruct`, snapshot `cc594898137f460bfe9f0759e9844b3ce807cfb5`, bf16 |
| Dữ liệu | HF `chengyewang/SciVer`, tải ngày 12/11/2026 (chưa ghi revision của HF) |

---

## 3. Dữ liệu (kết quả `scripts/00_check_data.py`)

- File: `valset.json` 1.000 mẫu, `testset.json` 2.000 mẫu. Testset **có nhãn công khai** (kiểu `bool`).
- Phân bố loại claim ở test: parallel 505, direct 502, sequential 499, analytical 494. Nhãn ở test: False 1.005, True 995. Ở val: True 505, False 495.
- Thư mục `papers/` có 1.191 file, `images/` có 3.756 ảnh. Tìm thấy đủ `paper_path` và ảnh: 3.004/3.004 ở test, 1.496/1.496 ở val. ID bằng chứng khớp hết với khóa `tables` / `image_paths`.
- Tên trường khớp với code gốc. Có thêm `origin_statement`, `perturbed_statement`, `perturbed_explanation`. **Ba trường này để lộ đáp án**; code gốc không đưa chúng vào prompt, chỉ dùng `claim`.
- Ngữ cảnh văn bản (toàn văn các mục cấp 1): trung bình khoảng 10,6–11,2 nghìn ký tự, tối đa khoảng 30,7 nghìn. Prompt dài nhất gặp phải là **35.425 token**, gồm cả token ảnh.

---

## 4. Cấu hình chạy và thời gian

| Tham số | Giá trị | Ghi chú |
|---|---|---|
| Prompt | `COT_PROMPT` gốc (4 mẫu theo loại claim) | không sửa |
| temperature / max_tokens | 1,0 / 10.240 | giống code gốc; seed không đặt, code gốc khai báo `GENERATION_SEED` nhưng không dùng |
| `limit_mm_per_prompt` | 2 ảnh | giống code gốc |
| `cpu_offload_gb` | 7 | bf16 khoảng 16,6 GB, không vừa 16 GB VRAM |
| `max_model_len` | 45.056 (val lô 0–11: 32.768) | paper để mặc định 128.000; xem §6 |
| `gpu_memory_utilization` | 0,86 | ban đầu 0,90, gây CUDA OOM khi gặp ảnh lớn |
| `max_num_seqs` | 16 | KV cache có 46.464 token |
| Chạy theo lô | 50 claim mỗi lô, chạy tiếp được sau khi gián đoạn | không ảnh hưởng prompt hay tham số sinh |

| | Valset | Testset |
|---|---:|---:|
| Tổng thời gian sinh (không tính lúc dừng hay sập) | 15,1 giờ | 26,6 giờ |
| Giây/claim, trung bình (nhanh nhất–chậm nhất theo lô) | 54,3 (28,9–82,5) | 47,8 (30,5–82,5) |
| Thời gian nạp mô hình | khoảng 2 phút | khoảng 2 phút |
| Số mẫu lỗi khi chạy (`run_error`) | 0 | 0 |

Mức tiêu thụ đo lúc chạy: GPU khoảng 85–95 W / 300 W, nhiệt độ khoảng 51 °C, VRAM 15,7/16,3 GB, băng thông VRAM khoảng 3%, CPU khoảng 6–12%, RAM của WSL khoảng 22,7/24 GB. Nút thắt là việc **chép 7 GB trọng số offload qua PCIe** ở mỗi bước sinh token, không phải sức tính của GPU.

---

## 5. Phân tích trên valset (dùng để định hướng E1+)

Chi tiết ở `outputs/e0_qwen7b/val/analysis_hparams.txt`. Script là `scripts/analyze_val_hparams.py`. **Chỉ dùng val**, đúng quy ước nhóm.

### 5.1. Độ ngẫu nhiên rất lớn (temperature 1,0; mỗi claim lấy 1 câu trả lời)
Có hai lần chạy trên cùng 49 claim (val lô 0: một lần với `max_model_len` 16k, đã lưu ở `val_old_maxlen16k/`, và một lần chính thức). Accuracy hai lần **giống nhau (69,4%)**, nhưng kết luận **chỉ trùng ở 27/49 claim (55%)**.
→ So sánh hai cấu hình bằng một lần chạy là rất nhiễu. Cần kiểm định cặp (McNemar, paired bootstrap), chạy nhiều lần, hoặc dùng temperature 0.

### 5.2. Mô hình thiên về "yes"
Mô hình nói yes ở 53,2% số claim, trong khi nhãn yes chỉ chiếm 50,5%. Recall cho claim Entailed là 57,8%, cho claim **Refuted chỉ 45,5%**. Kém nhất là parallel (35,2%) và analytical (40,7%). Mô hình phát hiện claim sai kém, dù prompt yêu cầu "skeptical". Prompt parallel và sequential giống hệt nhau. Prompt analytical yêu cầu "balanced".

### 5.3. Cách xử lý ảnh khác với ý định trong code
`prepare_qwen2_inputs` tạo `AutoProcessor(min_pixels=256·28², max_pixels=1280·28²)`, nhưng processor này chỉ dùng để dựng chat template. vLLM vẫn xử lý ảnh với giới hạn mặc định (tối đa khoảng 16k token mỗi ảnh). Có **589/1.000** claim vượt mức 1.280 token ảnh mà code có vẻ muốn đặt.
- Nhóm 25% claim có ảnh lớn nhất đạt 46,8%, trong khi nhóm ảnh nhỏ đạt khoảng 55%. Có thể bị nhiễu bởi độ phức tạp của bảng nên **chưa kết luận nhân quả**.
- Mọi ảnh, kể cả bảng PNG, đều bị lưu lại dưới dạng JPEG chất lượng mặc định. Chữ số nhỏ có thể bị nhòe. Đây là giả thuyết đáng kiểm tra cho Hướng 1.

### 5.4. Cách chấm gốc làm điểm cao lên khoảng 3 điểm
Có 34 claim mà cách chấm gốc tính đúng còn cách chấm chặt tính sai. Phần lớn là câu trả lời không có kết luận hợp lệ. Ngoài ra có những từ chứa chuỗi "yes" như *Bayesian*, *Reyes*.

### 5.5. Những tham số không phải nút thắt
- `MAX_TOKENS = 10.240` không ảnh hưởng: câu trả lời dài nhất khoảng 4.400 ký tự (khoảng 1.100 token), không câu nào bị cắt hay lặp.
- Accuracy không giảm đều theo độ dài ngữ cảnh: theo tứ phân vị lần lượt là 49,2 / 48,8 / 59,6 / 49,2%.

---

## 6. Khác biệt so với code và paper gốc

1. **vLLM 0.10.2 + torch 2.8.0+cu128 + transformers 4.56.1**, trong khi paper dùng vLLM 0.9.0.1. Bản cũ không có kernel cho sm_120 (RTX 5070 Ti).
2. **cpu_offload_gb = 7**, `gpu_memory_utilization = 0,86`, `max_num_seqs = 16`, để vừa GPU 16 GB.
3. **max_model_len**: paper để mặc định 128.000. Nhóm dùng 45.056 (mức tối đa mà KV cache cho phép). Val lô 0–11 (tính từ 0, tức claim 0–599) chạy với 32.768. Claim val 550 (34.597 token) bị lỗi ở 32.768 và đã được chạy lại với 45.056 (trường `redo_max_model_len`). Chỉ ảnh hưởng mức trần prompt + câu trả lời; câu trả lời chỉ khoảng 1k token nên coi như không đổi kết quả.
4. **Ép bật pinned memory** trong WSL (vLLM tự tắt), vì cpu-offload của vLLM V1 cần.
5. **Phần mã hóa ảnh (ViT) dùng torch SDPA** thay vì xFormers, vì xFormers gọi kernel FA3 của Hopper và lỗi trên sm_120. Khác biệt chỉ ở kernel tính attention, kết quả tương đương về toán.
6. `VLLM_ENABLE_V1_MULTIPROCESSING = 0`, để các bản vá trên có hiệu lực. Các bản vá nằm trong `src/run_full.py`, repo gốc không bị sửa.
7. **Chạy theo lô 50 claim** (paper chạy một lần cho cả file). Lô nào làm engine lỗi CUDA thì engine được khởi động lại và lô đó chạy lại theo nhóm nhỏ hơn (val lô 10, tính từ 0, chạy theo 2 nhóm 25; xem `crash_state.json`).
8. Báo thêm **cách chấm chặt** bên cạnh cách chấm gốc.
9. Không đặt seed, giống code gốc. Hệ quả là không tái lập được từng câu trả lời (§5.1).

---

## 7. Sự cố trong lúc chạy và cách xử lý

Số lô tính từ 0, khớp với tên file `chunks/chunk_XXXX.json` (lô k gồm claim 50k đến 50k+49).

| Thời điểm | Sự cố | Xử lý |
|---|---|---|
| 12/11 04:54 | `max_model_len` 16.384 nhỏ hơn prompt 19.251 token, cả lô lỗi, code chuyển sang chạy từng claim (206 s/claim) | Dừng, nâng lên 32.768, chạy lại từ đầu. Lô cũ lưu ở `val_old_maxlen16k/` |
| 12/11 14:21 | **CUDA OOM** ở val lô 10 (claim 515 có 2 ảnh, khoảng 11,6 nghìn patch mỗi ảnh); engine treo khoảng 2 giờ | Hạ `gpu_memory_utilization` 0,90 → 0,86; gặp lỗi engine thì thoát để script khởi động lại; lô 10 chạy lại theo 2 nhóm 25 |
| 12/11 17:17 | Val lô 11 và 12 có prompt 34.597 và 35.425 token, lớn hơn 32.768 | Chia đôi lô để cô lập claim lỗi; sau đó nâng lên 45.056 và chạy lại claim lỗi (claim 550) |
| 12/11 19:07 | **Màn hình xanh 0x00020001 (HYPERVISOR_ERROR)** khi đang chạy val lô 12, máy khởi động lại | Các lô xong đã lưu nên không mất; chạy tiếp lúc 21:03 |
| 14/11 01:36 | **Màn hình xanh 0x00000101 (CLOCK_WATCHDOG_TIMEOUT)** khi đang chạy test lô 32 | Chạy tiếp lúc 01:41, chỉ mất lô đang chạy dở |

Hai lần màn hình xanh đều thuộc tầng CPU / ảo hóa. Lúc đó GPU chỉ khoảng 51 °C, CPU khoảng 10%, nên **không phải do quá nhiệt**. Nghi vấn là BIOS / microcode của Arrow Lake trên Z890, mức ổn định của RAM khi bật XMP, hoặc Hyper-V khi tải bộ nhớ liên tục. File dump nằm ở `C:\WINDOWS\Minidump\111226-15171-01.dmp` và `111426-13765-01.dmp`.

---

## 8. Vấn đề còn tồn tại, cần nhóm quyết định

1. **Trình chấm chặt bỏ sót định dạng.** Khoảng 47/62 claim val "không đọc được" thực ra có kết luận, nhưng viết dạng `'Yes'` hoặc `$NO$`. Sửa regex thì số chấm chặt sẽ tăng nhẹ. Nếu sửa, phải chấm lại cả val lẫn test và ghi rõ.
2. **Độ ổn định của máy.** Nên cập nhật BIOS, kiểm tra hoặc tắt XMP, rồi chạy thử tải dài trước các đợt E1+.
3. **Tốc độ.** Một lượt chạy val mất khoảng 15 giờ. Các hướng: (a) lượng tử hóa FP8/AWQ để mô hình nằm gọn trong VRAM, nhanh hơn nhiều nhưng khác paper (bf16), nên phải **chạy lại E0 với cùng cấu hình** rồi mới so; (b) thuê GPU từ 24 GB trở lên; (c) giữ nguyên cấu hình và chấp nhận chậm.
4. **Thiết kế so sánh.** Vì độ ngẫu nhiên lớn (§5.1), cần chốt trước: temperature 1,0 + kiểm định cặp, hay temperature 0, hay chạy nhiều lần. Phải quyết định **trước** khi nhìn kết quả E1.
5. **Testset đã được chạy một lần cho E0** (Khoa đồng ý ngày 12/11; baseline chưa chỉnh gì). Từ giờ **không dùng điểm hay câu trả lời của test** để thiết kế E1–E7; testset để dành cho E8.
6. **Nhánh RAG** phải tự cài lại với Qwen2.5-VL-7B. Số RAG trong paper (GPT-4o-mini, Qwen-72B) chỉ để tham chiếu. Vẫn còn câu hỏi về kho ứng viên: ngữ cảnh của từng claim hay toàn bộ bài báo (CLAUDE.md §7, việc 5).

---

## 9. File và cách chạy lại

| Đường dẫn (trong `D:\FPTU\Capstone\test`) | Nội dung |
|---|---|
| `outputs/e0_qwen7b/{val,test}/Qwen2.5-VL-7B-Instruct.json` | Câu trả lời thô của từng claim (giữ nguyên các trường gốc, thêm `response`, `_idx`) |
| `outputs/e0_qwen7b/{val,test}/score.txt` | Bảng điểm |
| `outputs/e0_qwen7b/{val,test}/run_meta.json` | Phiên bản, tham số, danh sách khác biệt, commit |
| `outputs/e0_qwen7b/{val,test}/progress.log` | Thời gian từng lô, lỗi và cách xử lý |
| `outputs/e0_qwen7b/val/analysis_hparams.txt` | Phân tích ở §5 |
| `src/run_full.py`, `src/sciver_compat.py`, `src/score.py` | Chạy theo lô với các bản vá môi trường; chấm điểm |
| `wsl_setup/run_e0.sh`, `wsl_setup/launch_e0.ps1` | Chạy val rồi test, tự thử lại, giữ máy không ngủ |
| `wsl_setup/01…11_*.sh` | Các bước dựng môi trường |
| `scripts/00_check_data.py`, `scripts/analyze_val_hparams.py`, `scripts/watch_answers.py` | Kiểm tra dữ liệu, phân tích val, xem câu trả lời |

Bản đầy đủ, gồm từng lô `chunks/`, log vLLM và các log cũ ở `logs/old/`, nằm trong WSL tại `~/capstone-sciver/`.

Chạy lại từ PowerShell (khoảng 42 giờ cho cả 2 tập):

```powershell
Start-Process powershell -ArgumentList '-NoProfile','-ExecutionPolicy','Bypass','-File','D:\FPTU\Capstone\test\wsl_setup\launch_e0.ps1' -WindowStyle Hidden
```

Chấm lại một file kết quả trong WSL:

```bash
cd ~/capstone-sciver && conda activate sciver-vllm && python src/score.py outputs/e0_qwen7b/test/Qwen2.5-VL-7B-Instruct.json
```
