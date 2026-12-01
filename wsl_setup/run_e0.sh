#!/usr/bin/env bash
# E0 baseline Qwen2.5-VL-7B trên toàn bộ dataset đã tải: valset (1.000) rồi testset (2.000).
# Tự chạy lại (tối đa 5 lần mỗi tập) — run_full.py bỏ qua các lô đã xong.
set -uo pipefail
source "$HOME/miniconda3/etc/profile.d/conda.sh"
conda activate sciver-vllm
cd ~/capstone-sciver
tr -d '\r' < /mnt/d/FPTU/Capstone/test/wsl_setup/sync_code.sh | bash
export SCIVER_DATA=$PWD/data/SciVer SCIVER_REPO=$PWD/third_party/SciVer
export TOKENIZERS_PARALLELISM=false
mkdir -p logs outputs/e0_qwen7b
STATUS=outputs/e0_qwen7b/STATUS.txt
echo "BẮT ĐẦU $(date -Iseconds)" > "$STATUS"

for SPLIT in val test; do
  FILE=data/SciVer/${SPLIT}set.json
  OUT=outputs/e0_qwen7b/$SPLIT
  FINAL=$OUT/Qwen2.5-VL-7B-Instruct.json
  for ATTEMPT in $(seq 1 15); do
    [ -f "$FINAL" ] && break
    echo "$SPLIT: lần chạy $ATTEMPT bắt đầu $(date -Iseconds)" | tee -a "$STATUS"
    python src/run_full.py --data "$FILE" --out_dir "$OUT" --chunk 50 \
      --cpu_offload_gb 7 --max_model_len 45056 --gpu_mem 0.86 --max_num_seqs 16 \
      >> logs/e0_${SPLIT}_attempt${ATTEMPT}.log 2>&1
    RC=$?
    echo "$SPLIT: lần chạy $ATTEMPT kết thúc mã $RC $(date -Iseconds)" | tee -a "$STATUS"
    [ -f "$FINAL" ] || sleep 30
  done
  if [ -f "$FINAL" ]; then
    { echo "== Điểm $SPLIT"; python src/score.py "$FINAL"; } 2>&1 | tee -a "$STATUS" | tee "$OUT/score.txt"
  else
    echo "$SPLIT: THẤT BẠI sau 15 lần — xem logs/e0_${SPLIT}_attempt*.log" | tee -a "$STATUS"
    echo "DỪNG $(date -Iseconds)" >> "$STATUS"; exit 1
  fi
done
echo "HOÀN TẤT $(date -Iseconds)" >> "$STATUS"
