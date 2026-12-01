#!/usr/bin/env bash
# Giai đoạn 7: môi trường vLLM (Qwen2.5-VL-7B). Dùng conda-forge để khỏi phải chấp nhận ToS kênh Anaconda.
set -euo pipefail
source "$HOME/miniconda3/etc/profile.d/conda.sh"
cd ~/capstone-sciver
if ! conda env list | grep -q '^sciver-gpu '; then
  conda create -y -q -n sciver-gpu python=3.10 -c conda-forge --override-channels
fi
conda activate sciver-gpu
VLLM_VERSION="${VLLM_VERSION:-0.9.0.1}"
pip install -q "vllm==${VLLM_VERSION}" "openai==1.55.0" pillow requests tqdm python-dotenv aiolimiter aiohttp anthropic qwen-vl-utils "huggingface_hub[cli]"
python - <<'EOF'
import torch, vllm
print("vllm", vllm.__version__, "| torch", torch.__version__, "| CUDA build", torch.version.cuda)
print("cuda available:", torch.cuda.is_available(), "| capability:", torch.cuda.get_device_capability())
print("arch list:", torch.cuda.get_arch_list())
x = torch.randn(1024, 1024, device="cuda"); print("matmul ok:", (x @ x).sum().item() != 0)
EOF
pip freeze > outputs/requirements-gpu.lock.txt
echo "Xong 02_gpu_env.sh"
