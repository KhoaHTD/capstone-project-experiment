#!/usr/bin/env bash
# Chẩn đoán parity X1: chạy lại code SciVer gốc (run_full.py, như dòng original của Table 4, T=0)
# chỉ trên 20 claim parity → đo độ trùng Original-vs-Original (sàn nhiễu do thành phần lô ở T=0).
set -uo pipefail
source "$HOME/miniconda3/etc/profile.d/conda.sh"
conda activate sciver-vllm
cd ~/capstone-sciver
tr -d '\r' < /mnt/d/FPTU/Capstone/test/wsl_setup/sync_code.sh | bash
export SCIVER_DATA=$PWD/data/SciVer SCIVER_REPO=$PWD/third_party/SciVer
export TOKENIZERS_PARALLELISM=false PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
IDS=/mnt/d/FPTU/Capstone/test/external/sciver_pilot_x1/configs/experiments/x1_khoa_t0_parity_ids.txt
mkdir -p data/subsets outputs/noise_orig20_t0 logs
python - "$IDS" <<'PY'
import json, re, sys
ids = sorted(int(m.group(1)) for l in open(sys.argv[1]) for m in [re.match(r"validation-(\d+)", l.strip())] if m)
val = json.load(open("data/SciVer/valset.json", encoding="utf-8"))
val = val if isinstance(val, list) else list(val.values())
sub = []
for i in ids:
    q = dict(val[i]); q["claim_id"] = f"validation-{i}"; sub.append(q)
json.dump(sub, open("data/subsets/parity20_valset.json", "w", encoding="utf-8"), ensure_ascii=False)
print("subset", len(sub), ids)
PY
echo "== BẮT ĐẦU $(date -Iseconds)"
python src/run_full.py --data data/subsets/parity20_valset.json --out_dir outputs/noise_orig20_t0 --chunk 50 --temperature 0 \
  --cpu_offload_gb 7 --max_model_len 45056 --gpu_mem 0.86 --max_num_seqs 16
echo "== KẾT THÚC mã $? $(date -Iseconds)"
