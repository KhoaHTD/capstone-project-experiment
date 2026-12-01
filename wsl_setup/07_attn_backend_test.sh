#!/usr/bin/env bash
# FlashAttention đóng gói trong vLLM 0.9.0.1 không có kernel sm_120. Thử các backend attention khác (cùng phép tính).
# Dùng: bash 07_attn_backend_test.sh <BACKEND> [V1=1|0]
set -uo pipefail
source "$HOME/miniconda3/etc/profile.d/conda.sh"
conda activate sciver-gpu
cd ~/capstone-sciver
export TOKENIZERS_PARALLELISM=false
export VLLM_ATTENTION_BACKEND="${1:-TRITON_ATTN_VLLM_V1}"
export VLLM_USE_V1="${2:-1}"
echo "== VLLM_ATTENTION_BACKEND=$VLLM_ATTENTION_BACKEND VLLM_USE_V1=$VLLM_USE_V1"
python - <<'EOF' 2>&1 | grep -Ev "^(DEBUG)" | grep -Ei "SINH|nạp xong|backend|error|Error|attention" | tail -15
import time
from vllm import LLM, SamplingParams
t0 = time.time()
llm = LLM(model="Qwen/Qwen2.5-0.5B-Instruct", max_model_len=2048, gpu_memory_utilization=0.5)
print(f"nạp xong sau {time.time()-t0:.1f}s")
out = llm.generate(["The capital of France is"], SamplingParams(temperature=0, max_tokens=16))
print("SINH:", repr(out[0].outputs[0].text))
EOF
