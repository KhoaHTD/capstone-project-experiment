#!/usr/bin/env bash
# Cách B (D4): môi trường mới với vLLM 0.10.2 (torch 2.8.0 + CUDA 12.8, hỗ trợ Blackwell sm_120).
# Khác paper (vLLM 0.9.0.1) -> ghi vào báo cáo. Môi trường cũ sciver-gpu được giữ lại.
set -uo pipefail
source "$HOME/miniconda3/etc/profile.d/conda.sh"
cd ~/capstone-sciver
ENV=sciver-vllm
if ! conda env list | grep -q "^$ENV "; then
  conda create -y -q -n $ENV python=3.10 gcc gxx -c conda-forge --override-channels
fi
conda activate $ENV
# openai không ghim 1.55.0 (xung đột với vLLM 0.10.2); chỉ nhánh GPT của SciVer dùng gói này, Qwen không dùng.
pip install -q "vllm==0.10.2" openai pillow requests tqdm python-dotenv aiolimiter aiohttp anthropic qwen-vl-utils 2>&1 | grep -v "^ *$" | tail -5
echo "== Gói chính"; pip list 2>/dev/null | grep -Ei "^(torch|torchvision|xformers|vllm|transformers|triton|flashinfer-python|huggingface-hub) "
python - <<'EOF' 2>&1 | grep -v "^INFO"
import torch
print("torch", torch.__version__, "| CUDA build", torch.version.cuda, "| arch:", torch.cuda.get_arch_list())
x = torch.randn(1024, 1024, device="cuda"); print("matmul ok:", float((x @ x).sum()) != 0)
EOF
pip freeze > outputs/requirements-vllm-b.lock.txt
echo "Xong 08_env_vllm_b.sh"
