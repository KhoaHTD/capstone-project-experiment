# Chạy X1 trên máy thuê Runpod (vLLM 0.9.0.1)

Ngày 15/12/2026. Dùng sau khi đã có Pod (A40 48 GB, network volume 50 GB ở `/workspace`, template Runpod PyTorch) và đã đăng nhập SSH được.

## 1. Chép 3 file lên máy thuê (chạy trên máy bạn, PowerShell)

Thay IP và cổng bằng số ở mục **SSH over exposed TCP** trong tab Connect của Pod.

```powershell
$ip = "IP_CUA_POD"; $port = "CONG_CUA_POD"
```

```powershell
scp -P $port -i "$env:USERPROFILE\.ssh\id_ed25519" D:\FPTU\Capstone\test\runpod\setup.sh D:\FPTU\Capstone\test\runpod\requirements-vllm0901.lock.txt D:\FPTU\Capstone\test\runpod\prep_ketqua.tar.gz "root@${ip}:/workspace/"
```

## 2. Cài đặt (chạy trên máy thuê, một lần)

```bash
bash /workspace/setup.sh
```

Script cài Python 3.10, vLLM 0.9.0.1, repo sciver_pilot (`9b3294b`), SciVer gốc (`0a97282`), dữ liệu validation và model. Không tải testset. Bị ngắt giữa chừng thì chạy lại đúng lệnh này.

Thành công khi cuối màn hình có `XONG`, các phiên bản đúng `vllm 0.9.0.1`, `torch 2.7.0`, `transformers 4.51.3`, và `CUDA: True`.

## 3. Chạy thí nghiệm

Mở tmux để mất mạng thì job vẫn chạy:

```bash
tmux new -s x1
source /workspace/env.sh && cd /workspace/sciver_pilot_x1
```

Chạy **từng lệnh một**, xem kết quả rồi mới sang lệnh sau:

| Lệnh | Làm gì | Được đi tiếp khi |
|---|---|---|
| `STEP=check bash scripts/run_x1_cloud.sh` | kiểm máy, dữ liệu, danh sách loại | parity-check 291/291, không báo THIẾU |
| `STEP=b0 bash scripts/run_x1_cloud.sh` | baseline gốc, 291 claim, T=0 | không lỗi |
| `STEP=parity bash scripts/run_x1_cloud.sh` | kiểm pipeline trên 20 claim | dòng cuối là `PASS` |
| `STEP=g1 bash scripts/run_x1_cloud.sh` | đưa bảng dạng chữ, 291 claim | không lỗi |
| `STEP=report bash scripts/run_x1_cloud.sh` | so G1 với baseline | có `verdict_report.md` |

- `parity` ra `FAIL` thì dừng, không chạy `g1`.
- Baseline ở máy nhà đúng 75,9% trên 291 claim. Máy thuê lệch hơn khoảng 5 điểm thì dừng lại kiểm cài đặt.
- Thoát tmux mà vẫn để job chạy: nhấn `Ctrl+B` rồi `D`. Vào lại: `tmux attach -t x1`.

## 4. Lấy kết quả về rồi tắt máy

```powershell
New-Item -ItemType Directory -Force D:\FPTU\Capstone\test\outputs\runpod_x1
```

```powershell
scp -r -P $port -i "$env:USERPROFILE\.ssh\id_ed25519" "root@${ip}:/workspace/sciver_pilot_x1/outputs" "root@${ip}:/workspace/sciver_pilot_x1/logs" "root@${ip}:/workspace/pip_freeze_*.txt" D:\FPTU\Capstone\test\outputs\runpod_x1\
```

Kiểm file đã về đủ, rồi bấm **Stop** hoặc **Terminate** trên Runpod. Network volume vẫn tính tiền (khoảng 3,5 USD/tháng) cho đến khi xóa volume.

Lần sau thuê Pod mới với cùng volume: chạy lại `bash /workspace/setup.sh` (phần đã tải thì bỏ qua), rồi làm tiếp từ mục 3.

## Đã kiểm và chưa kiểm

- Đã chạy thử trên máy Khoa (không dùng GPU): bước 1–5 của `setup.sh`, với bộ gói rút gọn và ảnh có sẵn trong máy. Danh sách 161 gói giải được, không xung đột.
- **Chưa thử:** cài đủ 161 gói, tải model, và chạy vLLM 0.9.0.1 trên A40. Lần chạy đầu trên máy thuê mới xác nhận được.
- `transformers 4.51.3` là bản vLLM 0.9.0.1 dùng để kiểm thử. Paper chỉ ghi `vllm==0.9.0.1`, không ghi bản transformers.
