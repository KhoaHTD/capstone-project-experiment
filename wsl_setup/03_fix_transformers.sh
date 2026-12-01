#!/usr/bin/env bash
# vLLM 0.9.0.1 không import được với transformers >= 4.54 (lỗi đăng ký trùng 'aimv2').
# Ghim transformers về bản cùng thời (06/2025) và huggingface_hub < 1.0. Ghi vào báo cáo như khác biệt môi trường.
set -euo pipefail
source "$HOME/miniconda3/etc/profile.d/conda.sh"
conda activate sciver-gpu
cd ~/capstone-sciver
pip install -q "transformers==4.52.4" "huggingface_hub<1.0" 2>&1 | tail -3 || true
python - <<'EOF' 2>&1 | grep -v "^INFO"
import torch, vllm, transformers
print("vllm", vllm.__version__, "| torch", torch.__version__, "| CUDA build", torch.version.cuda,
      "| transformers", transformers.__version__)
print("cuda available:", torch.cuda.is_available(), "| capability:", torch.cuda.get_device_capability())
print("arch list:", torch.cuda.get_arch_list())
x = torch.randn(1024, 1024, device="cuda")
print("matmul ok:", float((x @ x).sum()) != 0)
EOF
pip freeze > outputs/requirements-gpu.lock.txt
