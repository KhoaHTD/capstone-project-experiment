#!/usr/bin/env bash
# Thử vLLM 0.9.0.1 + torch cu128 sinh văn bản thật với mô hình nhỏ (Qwen2.5-0.5B-Instruct, ~1 GB)
# để kiểm tra attention backend trên sm_120 trước khi chạy Qwen2.5-VL-7B.
set -uo pipefail
source "$HOME/miniconda3/etc/profile.d/conda.sh"
conda activate sciver-gpu
cd ~/capstone-sciver
export TOKENIZERS_PARALLELISM=false
python - <<'EOF' 2>&1 | grep -Ev "^(INFO|DEBUG)" | tail -40
import time, torch
from vllm import LLM, SamplingParams
t0 = time.time()
llm = LLM(model="Qwen/Qwen2.5-0.5B-Instruct", max_model_len=2048, gpu_memory_utilization=0.5, enforce_eager=False)
print(f"nạp xong sau {time.time()-t0:.1f}s")
out = llm.generate(["The capital of France is"], SamplingParams(temperature=0, max_tokens=16))
print("SINH:", repr(out[0].outputs[0].text))
print("attention backend:", getattr(llm.llm_engine, "attn_backend", "xem log"))
EOF
