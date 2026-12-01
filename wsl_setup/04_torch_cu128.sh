#!/usr/bin/env bash
# Cách A (D4): giữ vLLM 0.9.0.1, thay torch 2.7.0+cu126 bằng torch 2.7.0+cu128 (cùng phiên bản, khác bản build CUDA)
# để có kernel cho RTX 5070 Ti (sm_120). Ghi vào báo cáo như khác biệt môi trường.
set -uo pipefail
source "$HOME/miniconda3/etc/profile.d/conda.sh"
conda activate sciver-gpu
cd ~/capstone-sciver
IDX=https://download.pytorch.org/whl/cu128

echo "== Gói hiện tại"; pip list 2>/dev/null | grep -Ei "^(torch|torchvision|torchaudio|xformers|vllm|transformers) "

echo "== Cài torch 2.7.0 / torchvision 0.22.0 / torchaudio 2.7.0 bản cu128"
pip install -q --force-reinstall --no-deps "torch==2.7.0" "torchvision==0.22.0" "torchaudio==2.7.0" --index-url $IDX \
  && echo "torch cu128: OK" || echo "torch cu128: LỖI"

echo "== Thử xformers 0.0.30 bản cu128 (nếu có)"
pip install -q --force-reinstall --no-deps "xformers==0.0.30" --index-url $IDX \
  && echo "xformers cu128: OK" || echo "xformers cu128: không có bản cu128, giữ bản cũ"

echo "== Gói sau khi đổi"; pip list 2>/dev/null | grep -Ei "^(torch|torchvision|torchaudio|xformers|vllm|transformers) "

echo "== Kiểm tra torch trên GPU"
python - <<'EOF' 2>&1 | grep -v "^INFO"
import torch
print("torch", torch.__version__, "| CUDA build", torch.version.cuda)
print("capability:", torch.cuda.get_device_capability(), "| arch list:", torch.cuda.get_arch_list())
x = torch.randn(1024, 1024, device="cuda")
print("matmul ok:", float((x @ x).sum()) != 0)
EOF

echo "== Kiểm tra kernel biên dịch sẵn của vLLM (_C)"
python - <<'EOF' 2>&1 | grep -v "^INFO"
import torch, vllm
from vllm import _custom_ops as ops
x = torch.randn(4, 64, device="cuda", dtype=torch.bfloat16)
w = torch.ones(64, device="cuda", dtype=torch.bfloat16)
out = torch.empty_like(x)
ops.rms_norm(out, x, w, 1e-6)
torch.cuda.synchronize()
print("vllm", vllm.__version__, "| kernel rms_norm trên GPU: OK")
EOF
pip freeze > outputs/requirements-gpu.lock.txt
echo "Xong 04_torch_cu128.sh"
