#!/usr/bin/env bash
# Ghim transformers cùng thời với vLLM 0.10.2, rồi thử sinh văn bản với Qwen2.5-0.5B (backend attention mặc định).
set -uo pipefail
source "$HOME/miniconda3/etc/profile.d/conda.sh"
conda activate sciver-vllm
cd ~/capstone-sciver
pip install -q "transformers==4.56.1" "huggingface_hub<1.0" 2>&1 | tail -3
pip list 2>/dev/null | grep -Ei "^(transformers|huggingface-hub|vllm|torch) "
export TOKENIZERS_PARALLELISM=false
python - <<'EOF' 2>&1 | grep -Ei "SINH|nạp xong|Using .* backend|attention backend|Error|error" | tail -15
import time
from vllm import LLM, SamplingParams
t0 = time.time()
llm = LLM(model="Qwen/Qwen2.5-0.5B-Instruct", max_model_len=2048, gpu_memory_utilization=0.5)
print(f"nạp xong sau {time.time()-t0:.1f}s")
out = llm.generate(["The capital of France is"], SamplingParams(temperature=0, max_tokens=16))
print("SINH:", repr(out[0].outputs[0].text))
EOF
pip freeze > outputs/requirements-vllm-b.lock.txt
