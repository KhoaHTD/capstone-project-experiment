#!/usr/bin/env bash
# Chạy thử Qwen2.5-VL-7B (bf16 + cpu-offload) trên N mẫu ĐẦU của valset bằng code vLLM gốc của SciVer.
# Dùng: bash 09_qwen7b_smoke.sh [N=5] [CPU_OFFLOAD_GB=7] [OUT=outputs/qwen7b_smoke]
set -uo pipefail
N="${1:-5}"; OFF="${2:-7}"; OUT="${3:-outputs/qwen7b_smoke}"
source "$HOME/miniconda3/etc/profile.d/conda.sh"
conda activate sciver-vllm
cd ~/capstone-sciver
tr -d '\r' < /mnt/d/FPTU/Capstone/test/wsl_setup/sync_code.sh | bash
export SCIVER_DATA=$PWD/data/SciVer SCIVER_REPO=$PWD/third_party/SciVer
export TOKENIZERS_PARALLELISM=false VLLM_LOGGING_LEVEL=INFO
mkdir -p logs "$OUT"
LOG=logs/$(basename "$OUT").log
echo "== N=$N cpu_offload_gb=$OFF out=$OUT ($(date -Iseconds))" | tee "$LOG"
python src/run_vllm_patched.py --data data/SciVer/valset.json --max_num "$N" --out_dir "$OUT" \
  --cpu_offload_gb "$OFF" --max_model_len 16384 --gpu_mem 0.90 --max_num_seqs 8 --force_pin_memory --vit_attn sdpa 2>&1 | tee -a "$LOG" \
  | grep -Ei "patch|error|Traceback|memory|offload|Processed prompts|elapsed|sec_per|Loading took|model weights|KV cache|backend" | tail -40
echo "== Chấm điểm"
python src/score.py "$OUT/Qwen2.5-VL-7B-Instruct.json" 2>&1 | tee -a "$LOG"
echo "== repo gốc có bị đổi không:"; git -C third_party/SciVer status --short
