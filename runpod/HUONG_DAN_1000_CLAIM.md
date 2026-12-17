# Chạy pipeline X1 trên đủ 1.000 claim validation, máy thuê Runpod

Cập nhật 17/12/2026 cho commit `411f685` (nhánh `exp/configs-x1-full-validation-criterion`, PR 25). Commit này nằm trên `c49ae82` (Trường) và `afa3527` (Vương). Dựa trên 4 lượt baseline đã chạy xong trên chính volume này ngày 16/12 (t0, t1, t1_s1, t1_s2).

Người đọc: Claude của Vương và Trường, và người cầm máy. Đọc hết file trước khi gõ lệnh đầu tiên. Nếu nhóm đẩy commit mới hơn `411f685`, đọc lại `docs/x1_cloud/README.md` và đầu file `configs/experiments/x1_cloud_full_t0.yaml` của commit đó. Chỗ nào khác file này thì theo repo, nhưng các quy tắc ở mục 0 vẫn giữ.

Ghi chú về mức chắc chắn:
- **[đã chạy]**: đã làm thật trên Pod A40 với volume này, kết quả tốt.
- **[chưa thử]**: suy ra từ code, chưa ai chạy trên Pod. Gặp lỗi ở các bước này thì dừng và báo, đừng tự sửa cho qua.

---

## 0. Quy tắc cho Claude (bắt buộc)

1. **Không đụng testset.** Không chạy `download_sciver_val.py --split test`, không dùng `configs/frozen/*test*`, không chép `testset.json` lên Pod. Nhóm chỉ chạy test một lần ở E8.
2. **Hỏi người cầm máy trước mỗi bước dùng GPU** (mục 5.6 parity, 5.7 IMG + G1). Câu "có thể chạy … không" là câu hỏi, chưa phải đồng ý.
3. **Mỗi lúc chỉ một job GPU.** Không chạy song song hai lệnh vLLM.
4. **Không chạy `STEP=b0`**, `scripts/b0_run_sciver.py` không có `--claims`, hay `main.py` gốc trên cả 1.000 claim. Những lệnh này chạy cả tập một lần, đã làm Pod A40 (50 GB RAM) bị hệ thống giết (oom_kill) ngày 15–16/12. B0 lấy từ file đã có (mục 5.4).
5. **Không xóa, không ghi đè** những thứ của nhóm trên volume: `/workspace/results/` (4 lượt baseline), `/workspace/envs/`, `/workspace/hf_cache/`, `/workspace/python/`, các file `.sh` và `.py` ở `/workspace/`. Không xóa network volume.
6. **Không sửa `third_party/SciVer`.** Không chạy lại prep 291 claim (`data/processed/validation`, đã khóa sha256).
7. **Không sửa config hay danh sách loại trên Pod.** Danh sách loại và tiêu chí đã chốt và commit ngày 17/12, trước khi chạy. sha256 của danh sách bị khóa vào manifest khi mở lượt chạy. Mọi thay đổi phải được nhóm đồng ý, commit và push trước khi chạy.
8. Không đưa khóa SSH, token hay thông tin tài khoản vào log, commit hay tin nhắn.
9. Ghi lại hết: commit đã chạy, lệnh, giờ bắt đầu và kết thúc, mọi chỗ khác code gốc. Kết quả âm cũng ghi.

---

## 1. Trên volume đã có gì

Network volume `ambitious_green_boa`, vùng **CA-MTL-1**, 50 GB, gắn vào Pod ở `/workspace`. **[đã chạy]**

| Đường dẫn | Nội dung |
|---|---|
| `/workspace/env.sh` | `source` file này là vào môi trường (venv + HF_HOME…) |
| `/workspace/envs/sciver/` | Python 3.10, **vLLM 0.9.0.1, torch 2.7.0, transformers 4.51.3** |
| `/workspace/python/` | Python mà venv dùng (nằm trên volume) |
| `/workspace/hf_cache/` | model `Qwen/Qwen2.5-VL-7B-Instruct` @ `cc594898137f460bfe9f0759e9844b3ce807cfb5` |
| `/workspace/sciver_pilot_x1/` | repo sciver_pilot, đang ở `9b3294b` |
| `…/third_party/SciVer/` | SciVer gốc @ `0a97282` |
| `…/data/raw/SciVer/` | `valset.json` (1.000 claim) + bài báo + ảnh. **Không có testset.** |
| `…/data/processed/validation/` | prep 291 claim chỉ bảng (đã khóa sha256) |
| `/workspace/results/{t0,t1,t1_s1,t1_s2}/` | 4 lượt baseline code gốc trên 1.000 claim val (mục 2) |
| `/workspace/setup.sh`, `requirements-vllm0901.lock.txt`, `prep_ketqua.tar.gz` | cài đặt và kiểm phiên bản |
| `/workspace/run_chunked.py`, `run_baseline.sh`, `run_queue.sh` | chạy code gốc theo lô 50 claim |

Danh sách này suy ra từ `setup.sh` và các lượt đã chạy. Lần cuối có Pod gắn volume là tối 16/12. Vào Pod thì `ls /workspace` để xác nhận lại.

**Chưa có trên volume:**
- code commit `411f685`;
- prep cho 1.000 claim (`data/processed_full/`);
- file B0 dạng pipeline đọc được;
- `make_b0_from_t0.py` (Khoa gửi kèm file này).

Commit `411f685` nối tiếp `9b3294b` và không đổi `pyproject.toml` hay requirements, nên venv trên volume dùng được, không cần cài thêm.

---

## 2. Những gì đã chạy thành công (để đối chiếu)

Cả 4 lượt dùng `run_baseline.sh` → `run_chunked.py`: gọi đúng `generate_response` của SciVer gốc, cùng prompt CoT, `max_tokens` 10240, cùng tham số `LLM(...)` của SciVer. Chỉ khác code gốc ở chỗ chạy **theo lô 50 claim** và nạp model một lần. GPU NVIDIA A40 48 GB, driver 595.112.13. **[đã chạy]**

| Lượt | Tham số | Thời gian | Chấm gốc | Chấm chặt v2 |
|---|---|---|---|---|
| **t0** | T=0, ghim model cc594898 | 50 phút | **61,3** | **61,2** |
| t1 | T=1.0 như `main.py`, seed vLLM mặc định 0 | 41 phút | 57,4 | 56,1 |
| t1_s1 | T=1.0, seed 1 | 40 phút | 56,3 | 55,0 |
| t1_s2 | T=1.0, seed 2 | 42 phút | 56,1 | 54,8 |

Nạp model mất khoảng 224 giây. Cả 4 file có đủ 1.000 dòng, đúng thứ tự `valset.json`.

Lượt t0 chia theo nhóm bằng chứng (chấm gốc, chưa loại claim nào):

| Nhóm | Số claim | t0 A40 |
|---|---|---|
| chỉ bảng | 291 | 73,9 |
| bảng + biểu đồ | 194 | 56,7 |
| chỉ biểu đồ | 515 | 55,9 |

**Bài học từ các lượt trước:**
- Chạy cả 1.000 claim một lần thì engine vượt 50 GB RAM và bị giết. Chạy theo lô thì ổn.
- `AUTO_STOP=1` xóa Pod ngay khi xong. Kết quả vẫn còn trên volume, nhưng muốn tải về phải thuê Pod khác. **Luôn tải kết quả về trước rồi mới tắt Pod.**
- Pod mới trên host mới mất vài phút giải nén image trước khi SSH được. Đây là bình thường.
- Có lúc CA-MTL-1 báo hết A40. Nhấn F5, chọn lại, hoặc giảm Container disk xuống 30 GB rồi thử lại.
- Runpod S3 API không hỗ trợ CA-MTL-1, nên chỉ lấy file ra được bằng `scp` qua một Pod đang chạy.
- Container disk bị xóa khi Stop/Terminate. Chỉ những gì trong `/workspace` mới còn.

---

## 3. Việc làm ở nhà trước khi thuê Pod

1. **Chốt commit sẽ chạy** (hiện là `411f685`) và push lên GitHub. Pod sẽ `git fetch` từ GitHub. Nhánh này chưa vào `main`; dùng commit hash là chắc nhất.
2. **Lấy sha256 prep ở máy đã lập danh sách loại.** Danh sách 78 claim được lập từ prep `data/processed_full` ở máy của Vương hoặc Trường. Prep trên Pod phải ra giống hệt. Ở máy đó chạy:
   ```bash
   sha256sum data/processed_full/validation/{gold.jsonl,claims_input.jsonl,tables/G1.jsonl}
   ```
   Lưu 3 dòng này để so ở mục 5.3.
3. (Tùy chọn) Mang luôn prep từ máy nhà lên, thay vì chạy lại trên Pod:
   ```bash
   tar -czf prep_full.tar.gz data/processed_full
   ```
   Hai cách đều được, miễn sha256 khớp.

---

## 4. Thuê Pod (người cầm tài khoản Runpod làm) [đã chạy]

Tài khoản và tiền là của Khoa, nên Khoa deploy và tắt Pod. Người chạy (Vương hoặc Trường) SSH vào từ máy mình theo mục 4.1.

### 4.1 Cho máy người chạy vào được Pod (làm trước khi deploy)

Người chạy làm bước 1–2 trên máy mình (Windows PowerShell).

**Bước 1. Kiểm đã có khóa chưa:**

```powershell
Test-Path $env:USERPROFILE\.ssh\id_ed25519.pub
```

Nếu ra `False` thì tạo khóa mới, Enter qua hết các câu hỏi:

```powershell
ssh-keygen -t ed25519 -C "ten-runpod"
```

**Bước 2. Gửi Khoa khóa CÔNG KHAI.** Chạy lệnh dưới rồi gửi Khoa nguyên dòng bắt đầu bằng `ssh-ed25519 …`:

```powershell
Get-Content $env:USERPROFILE\.ssh\id_ed25519.pub
```

Chỉ gửi file `.pub`. File `id_ed25519` (không đuôi) là khóa riêng, không gửi cho ai, không dán vào chat hay commit.

**Bước 3. Khoa thêm khóa vào Runpod.**
- Trước khi deploy: Runpod → **Settings** → **SSH Public Keys**, giữ khóa cũ, xuống dòng rồi dán thêm khóa mới (mỗi khóa một dòng). Hoặc dán vào ô khóa SSH ở trang deploy. Runpod chỉ nạp khóa lúc tạo Pod, nên phải thêm trước khi bấm Deploy.
- Nếu Pod đã chạy rồi: Khoa SSH vào Pod, chạy lệnh dưới với nguyên dòng khóa nhận được:
  ```bash
  echo "ssh-ed25519 AAAA... ten-runpod" >> ~/.ssh/authorized_keys
  ```

**Bước 4. Khoa gửi IP và cổng** (tab Connect → SSH over exposed TCP). Người chạy vào bằng:

```powershell
ssh root@<IP> -p <CỔNG> -i $env:USERPROFILE\.ssh\id_ed25519
```

Lần đầu máy hỏi có tin host không thì gõ `yes`. Mọi lệnh `scp` trong file này cũng dùng khóa đó: thay `-i <khóa>` bằng `-i $env:USERPROFILE\.ssh\id_ed25519`.

**Lưu ý:**
- `make_b0_from_t0.py` (và `prep_full.tar.gz` nếu mang prep từ nhà) phải có sẵn trên máy người chạy để `scp` lên.
- Claude gõ lệnh qua SSH thì job dài (parity, IMG + G1) vẫn phải chạy trong tmux trên Pod. Máy người chạy tắt hay rớt mạng thì job vẫn chạy.
- Nếu cả Vương lẫn Trường cùng vào Pod, chốt trước một người gõ lệnh. Không chạy hai job GPU song song.
- Tải kết quả về xong (mục 6) thì báo Khoa Stop/Terminate Pod.

### 4.2 Deploy Pod (Khoa làm)

1. Runpod → **Pods** → **Deploy**, chọn **Secure Cloud**.
2. **Network volume**: `ambitious_green_boa`. Pod phải ở vùng CA-MTL-1.
3. **GPU**: **A40**, số lượng **1** (khoảng 0,60 USD/giờ). Đừng bấm nhầm H100.
4. **Template**: Runpod PyTorch chính thức. Lần trước dùng dòng **CUDA 12.8.1 · Ubuntu 24.04**.
5. **Container disk**: 30 GB.
6. Bật **SSH terminal access** và dán khóa công khai. Tắt Jupyter.
7. Xem giá ở khung Summary, rồi **Deploy On-Demand**. **Từ lúc này bắt đầu tính tiền.**
8. Tab **Connect** → mục **SSH over exposed TCP** → lấy IP và cổng.

```bash
ssh root@<IP> -p <CỔNG> -i <đường dẫn khóa riêng>
```

---

## 5. Các bước trên Pod

Mọi lệnh chạy trong tmux, để mất mạng thì job vẫn chạy.

```bash
tmux new -s full          # vào lại sau khi rớt mạng: tmux attach -t full
```

Thoát tmux mà vẫn để job chạy: nhấn `Ctrl+B` rồi `D`.

### 5.1 Kiểm môi trường (CPU, vài phút) [đã chạy]

```bash
ls /workspace
bash /workspace/setup.sh
```

`setup.sh` chạy lại được; phần đã có thì bỏ qua. Thành công khi cuối màn hình có:
- `XONG`;
- `vllm 0.9.0.1`, `torch 2.7.0`, `transformers 4.51.3`;
- `CUDA: True`;
- dòng model "(trùng bản nhóm dùng)".

⚠ `setup.sh` **checkout repo về `9b3294b`**. Vì vậy phải chạy nó **trước** bước 5.2. Lỡ chạy lại sau đó thì làm lại 5.2.

### 5.2 Lấy code đã chốt

```bash
source /workspace/env.sh && cd /workspace/sciver_pilot_x1
git status --short | grep -v '^??' | head   # không được có file đã track bị sửa
git fetch origin
git checkout 411f685                        # hoặc commit mới hơn nhóm đã chốt
git log -1 --format='%H %s'                 # chép dòng này vào ghi chú
```

`sciverx` được cài dạng editable từ thư mục này, và `run_x1_cloud.sh` tự đặt `PYTHONPATH=src`, nên không cần cài lại.

### 5.3 Prep 1.000 claim (CPU) [chưa thử trên Pod]

Cách 1, chạy trên Pod:

```bash
CFG=configs/experiments/x1_cloud_full_t0.yaml STEP=prep bash scripts/run_x1_cloud.sh
```

Cách 2, mang từ máy nhà lên. Trên máy nhà chạy:

```bash
scp -P <CỔNG> -i <khóa> prep_full.tar.gz root@<IP>:/workspace/
```

Rồi trên Pod:

```bash
tar --no-same-owner -xzf /workspace/prep_full.tar.gz -C /workspace/sciver_pilot_x1
```

Sau đó kiểm, bắt buộc:

```bash
wc -l data/processed_full/validation/claims_input.jsonl      # 1000
sha256sum data/processed_full/validation/{gold.jsonl,claims_input.jsonl,tables/G1.jsonl}
```

So với 3 dòng sha256 ở mục 3. **Khác thì dừng.** Prep khác nghĩa là danh sách loại 78 claim không còn khớp với bảng chữ sẽ đưa vào mô hình.

### 5.4 Đặt file B0 và kiểm (CPU)

B0 là lượt **t0** ở mục 2: code SciVer gốc, T=0, 1.000 claim, cùng môi trường. File gốc chưa có khóa `claim_id` hay `_idx`, nên nếu chép thẳng thì `b0-import` báo lỗi "dòng kết quả không có claim_id hay _idx". Script dưới đây chỉ thêm hai khóa đó, sau khi kiểm từng dòng khớp `valset.json` theo thứ tự. Câu trả lời giữ nguyên.

Chép script lên Pod. Chạy trên máy nhà:

```bash
scp -P <CỔNG> -i <khóa> make_b0_from_t0.py root@<IP>:/workspace/
```

Trên Pod:

```bash
cd /workspace/sciver_pilot_x1
python /workspace/make_b0_from_t0.py \
  --t0 /workspace/results/t0/responses/Qwen2.5-VL-7B-Instruct.json \
  --valset data/raw/SciVer/valset.json \
  --out outputs/b0_cloud/full_t0_run1/Qwen2.5-VL-7B-Instruct.json
python -m sciverx b0-import --config configs/experiments/x1_cloud_full_t0.yaml
```

- `make_b0_from_t0.py` phải in `xong: 1000 claim, khớp valset theo thứ tự`. Script đã thử trên đúng file t0 ở máy Khoa.
- `b0-import` phải in `1000/1000 claim`. **[chưa thử]**
- Script cũng ghi `run_meta.json` (nguồn, sha256) và chép `run_meta_t0_goc.json` (môi trường lượt t0) vào cùng thư mục, để làm phần "ghi môi trường của lượt B0" mà README yêu cầu.

Cần ghi vào báo cáo: B0 chạy trên một Pod A40 khác (ngày 16/12), cùng phiên bản thư viện và cùng model, theo lô 50 claim. IMG và G1 chạy trên Pod mới.

### 5.5 Kiểm trước khi chạy (CPU)

```bash
CFG=configs/experiments/x1_cloud_full_t0.yaml STEP=check bash scripts/run_x1_cloud.sh
```

Bước này:
- in phiên bản và sha256 prep;
- kiểm danh sách loại đã commit (78 claim);
- đếm token: số lớn nhất phải dưới 49.152 − 10.240 = 38.912;
- chạy `parity-check` (prompt và ảnh của pipeline so với code gốc) trên 1.000 claim.

Có báo THIẾU hay lỗi thì dừng.

### 5.6 Parity 20 claim trên máy thuê (GPU, khoảng 15 phút) — BẮT BUỘC [chưa thử]

Khoa chốt ngày 17/12: parity phải chạy lại trên chính máy thuê. Comment trong config ghi "Parity không chạy lại: dùng kết quả parity của x1_cloud_g1_t0", nhưng lượt đó **chưa từng chạy trên máy thuê**, nên không có gì để dùng lại. Bước này cũng là lần chạy thử đầu tiên của pipeline trên vLLM 0.9.0.1 / A40, trước khi tốn 2 giờ cho IMG + G1.

**Hỏi người cầm máy trước.** Sau đó chạy:

```bash
CFG=configs/experiments/x1_cloud_full_t0.yaml
python -m sciverx b0-subset --config $CFG          # CPU: ghi data/processed_full/validation/b0/subset.json
CFG=$CFG STEP=parity bash scripts/run_x1_cloud.sh
```

Không cần `STEP=b0`: phần parity chỉ cần `subset.json` (do `b0-subset` ghi) và file B0 ở mục 5.4.

`STEP=parity` làm ba việc:
1. Chạy lại code SciVer gốc, T=0, trên 20 claim trong `configs/experiments/x1_khoa_t0_parity_ids.txt`. Đầu ra ở `outputs/b0_cloud/t0_parity_rerun/`. Chỉ 20 claim nên không lo hết RAM.
2. Chạy IMG của pipeline trên cùng 20 claim (config `x1_cloud_t0_parity.yaml`, dùng prep 291 claim).
3. Chạy `x1_parity_cmp.py` để so.

Đọc 3 dòng `[parity]` ở cuối:
- `IMG~B0`, `B0 rerun~B0`, `IMG~rerun`: số claim trùng kết luận (chấm chặt v2).
- `McNemar p`: so "IMG lệch B0" với "code gốc tự lệch B0". **PASS** khi p ≥ 0,05, không câu trả lời rỗng, không claim lỗi.
- Dòng "FAIL → dừng…" luôn được in ở cuối. Đó chỉ là lời nhắc, kết quả thật nằm ở dòng `[parity] … -> PASS/FAIL`.

Lưu ý khi đọc:
- "B0 lượt 1" ở đây là lượt t0 chạy trên Pod khác (16/12). Vì vậy "code gốc tự lệch" gồm cả chênh lệch giữa hai máy, và phép so dễ PASS hơn một chút. Đọc thêm `IMG~rerun`: cột này so IMG với code gốc chạy **trên cùng Pod mới**, gần 20/20 là tốt. Ghi cả ba con số vào báo cáo.
- 20 claim parity đều là claim chỉ bảng. Phần biểu đồ được kiểm qua dòng `IMG_vs_B0` trên 1.000 claim ở bước report.

**FAIL thì dừng**, không chạy 5.7. Gửi cho nhóm log `logs/x1_cloud_parity_*.log` và `outputs/runs/*x1_cloud_t0_parity*/eval/parity_cmp.json`.

### 5.7 Chạy IMG + G1 (GPU, ước khoảng 2 giờ) [chưa thử]

**Chỉ chạy khi parity PASS. Hỏi người cầm máy trước.** Đây là bước tốn tiền chính.

```bash
CFG=configs/experiments/x1_cloud_full_t0.yaml STEP=g1 bash scripts/run_x1_cloud.sh
```

Lệnh chạy cả hai điều kiện trong config (`table_conditions: [IMG, G1]`), mỗi điều kiện 1.000 claim, T=0. Thời gian ước theo lượt t0 (50 phút cho 1.000 claim), nhân hai, cộng thời gian nạp model. G1 đưa bảng dạng chữ nên prompt dài hơn, có thể lâu hơn.

- Parity mới chạy pipeline trên 20 claim chỉ bảng. Đây là lần đầu chạy claim có biểu đồ và chạy 1.000 claim, nên xem kỹ log ở lô đầu tiên. Lỗi ngay lô đầu thì dừng và báo, đừng sửa code trên Pod.
- Bị ngắt thì chạy lại đúng lệnh; `verify` làm tiếp từ chỗ dừng.

Theo dõi RAM bằng cửa sổ tmux khác (`Ctrl+B` rồi `C`):

```bash
watch -n 30 'echo $(( $(cat /sys/fs/cgroup/memory.current) / 1000000000 )) GB / $(cat /sys/fs/cgroup/memory.max)'
```

RAM lên sát 50 GB thì báo người cầm máy.

### 5.8 Báo cáo (CPU)

```bash
CFG=configs/experiments/x1_cloud_full_t0.yaml STEP=report bash scripts/run_x1_cloud.sh
```

Kết quả ở `outputs/runs/<run_id>/eval/verdict_report.md`, mục 3.

- **Dòng chính** (chốt trước khi chạy): `G1_vs_IMG/pred_new/table_only`, góc nhìn t0, 219 claim. G1 thắng khi McNemar chính xác p < 0,05 **và** CI 95% bootstrap không chứa 0. Chênh nhỏ hơn mức phát hiện (khoảng 9–10 điểm) thì ghi "chưa kết luận được".
- **Các dòng phụ, chỉ báo:** `G1_vs_B0/.../all_claims`, `/table+chart`, `/<nhóm>/all_claims`, `/chart_only`, `IMG_vs_B0`.

Kiểm hợp lý:
- B0 khoảng 61 (t0 A40: 61,3 chấm gốc, 61,2 chặt v2). Lệch quá khoảng 5 điểm thì dừng: có thể nhầm file T=1 (khoảng 56) hoặc ghép sai.
- `G1_vs_IMG/chart_only` phải gần 0, vì hai bên nhận cùng prompt; chỉ có nhiễu.
- `IMG_vs_B0` lệch nhiều thì pipeline chưa bám code gốc. Phải xem lại trước khi tin dòng chính.

---

## 6. Tải kết quả về rồi tắt Pod

Chạy trên máy nhà. Lệnh viết một dòng để chạy được cả PowerShell lẫn bash:

```bash
scp -r -P <CỔNG> -i <khóa> root@<IP>:/workspace/sciver_pilot_x1/outputs/runs root@<IP>:/workspace/sciver_pilot_x1/outputs/b0_cloud root@<IP>:/workspace/sciver_pilot_x1/logs <thư mục trên máy nhà>/
```

Kiểm đã về đủ: `verdict_report.md`, các `verifier_outputs.jsonl` của IMG và G1, `manifest.json`, log. Sau đó trên Runpod bấm **Stop** rồi **Terminate** Pod. Kết quả vẫn còn trên volume.

Network volume tính tiền khoảng 0,23 USD/ngày cho đến khi xóa. Việc xóa volume do Khoa quyết định.

---

## 7. Thời gian và tiền (ước)

| Việc | Thời gian |
|---|---|
| Pod khởi động trên host mới | 5–10 phút |
| `setup.sh`, checkout, prep, B0, check | khoảng 15–30 phút (CPU, Pod vẫn tính tiền) |
| parity 20 claim (2 lần nạp model) | khoảng 15 phút |
| IMG + G1, 1.000 claim mỗi bên | khoảng 2 giờ, có thể hơn |
| report, tải về | khoảng 10 phút |

Tổng khoảng 2,5–3 giờ A40, tức 1,5–2 USD. Hỏi Khoa số dư thật trước khi thuê. Ngày 16/12 còn khoảng 6,8 USD, chưa trừ Pod tạm và tiền volume sau đó.

---

## 8. Ghi vào báo cáo sau khi chạy

- Commit sciver_pilot đã chạy, commit SciVer `0a97282`, model `cc594898`.
- Môi trường Pod mới (log `run_x1_cloud.sh` có in) và môi trường lượt B0 (`run_meta_t0_goc.json`).
- B0 = lượt t0 ngày 16/12, Pod khác, theo lô 50 claim, chỉ thêm `claim_id`/`_idx`.
- `max_model_len` 49.152 cho IMG/G1 (code gốc không đặt).
- Danh sách loại: 78 claim, sha256 (log `check` có in).
- Parity 20 claim: ba con số IMG~B0, B0 rerun~B0, IMG~rerun, p McNemar, PASS/FAIL; ghi rõ B0 lượt 1 là t0 của Pod khác.
- Dòng chính và các dòng phụ, cả hai cách chấm, từng nhóm claim. Không viết "cải thiện" khi chưa qua tiêu chí đã chốt.
