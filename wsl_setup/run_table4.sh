#!/usr/bin/env bash
# Khuôn Table 4 của SciVer trên toàn bộ valset (1.000 claim), Qwen2.5-VL-7B, temperature 0:
#   original  — đầu vào gốc, không tìm thêm (= E0 nhưng temperature 0)
#   A_SD_bm25 — + top-5 BM25 trên kho kiểu SciVer (caption + mô tả Qwen)
#   B_G1_bm25 — + top-5 BM25 trên kho bảng từng hàng
#   C_G1_hybrid — + top-5 hybrid (BM25 + all-mpnet, RRF) trên kho bảng từng hàng
# Dùng: bash run_table4.sh <run_dir_truy_xuat> [danh sách dòng...]   (mặc định cả 4 dòng)
# Tự chạy lại tối đa 40 lần mỗi dòng (29/11: lỗi driver "device not ready" lặp lại ~1–2 giờ/lần; 15 không đủ) — run_full.py bỏ qua các lô đã xong.
set -uo pipefail
source "$HOME/miniconda3/etc/profile.d/conda.sh"
conda activate sciver-vllm
cd ~/capstone-sciver
tr -d '\r' < /mnt/d/FPTU/Capstone/test/wsl_setup/sync_code.sh | bash
export SCIVER_DATA=$PWD/data/SciVer SCIVER_REPO=$PWD/third_party/SciVer
export TOKENIZERS_PARALLELISM=false PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
RUN=${1:?thiếu thư mục lượt chạy truy xuất}
shift
ROWS=${*:-original A_SD_bm25 B_G1_bm25 C_G1_hybrid}
GPU_ARGS=${GPU_ARGS:---cpu_offload_gb 7 --max_model_len 45056 --gpu_mem 0.86 --max_num_seqs 16}
OUTROOT=outputs/table4_qwen7b_t0
RUNTAG=$(date +%m%d_%H%M)   # tên log riêng cho mỗi lần khởi động script, không ghi chồng log cũ
mkdir -p logs "$OUTROOT"
STATUS=$OUTROOT/STATUS.txt
echo "BẮT ĐẦU $(date -Iseconds) run=$RUN rows=$ROWS gpu=$GPU_ARGS" >> "$STATUS"

for ROW in $ROWS; do
  OUT=$OUTROOT/$ROW
  FINAL=$OUT/Qwen2.5-VL-7B-Instruct.json
  BLK=""
  if [ "$ROW" != original ]; then
    POOLM=${ROW#*_}                       # SD_bm25 / G1_bm25 / G1_hybrid
    BLK="--blocks $RUN/blocks/${POOLM}.jsonl"
    [ -f "$RUN/blocks/${POOLM}.jsonl" ] || { echo "$ROW: thiếu $RUN/blocks/${POOLM}.jsonl" | tee -a "$STATUS"; exit 1; }
  fi
  for ATTEMPT in $(seq 1 40); do
    [ -f "$FINAL" ] && break
    echo "$ROW: lần chạy $ATTEMPT bắt đầu $(date -Iseconds)" | tee -a "$STATUS"
    python src/run_full.py --data data/SciVer/valset.json --out_dir "$OUT" --chunk 50 --temperature 0 \
      $GPU_ARGS $BLK >> logs/table4_${ROW}_${RUNTAG}_attempt${ATTEMPT}.log 2>&1
    RC=$?
    echo "$ROW: lần chạy $ATTEMPT kết thúc mã $RC $(date -Iseconds)" | tee -a "$STATUS"
    [ -f "$FINAL" ] || sleep 30
  done
  if [ -f "$FINAL" ]; then
    { echo "== Điểm $ROW"; python src/score.py "$FINAL"; } 2>&1 | tee -a "$STATUS" | tee "$OUT/score.txt"
  else
    echo "$ROW: THẤT BẠI sau 40 lần — xem logs/table4_${ROW}_*attempt*.log" | tee -a "$STATUS"
    echo "DỪNG $(date -Iseconds)" >> "$STATUS"; exit 1
  fi
done
echo "HOÀN TẤT $(date -Iseconds)" >> "$STATUS"
