#!/usr/bin/env bash
# Chuỗi tự động qua đêm (khuôn Table 4):
#  1) chờ Qwen mô tả bảng xong;
#  2) chạy thử runner Table 4 trên 16 claim đầu (cấu hình GPU của E0), có và không có khối tìm thêm (khối từ
#     lượt kiểm tra code G1cap) — để biết cấu hình GPU cho 4 lượt chạy chính;
#  3) chờ tải ảnh biểu đồ xong;
#  4) job_table4_prepare.sh: mô tả biểu đồ → 2 kho → embedding → truy xuất → Recall → khối top-5.
# 4 lượt chạy Qwen chính KHÔNG tự chạy: xem Recall và kết quả chạy thử trước.
L=~/capstone-sciver/logs/chain_table4.log
log() { echo "[$(date -Iseconds)] $*" >> "$L"; }
log "BẮT ĐẦU"
until grep -q -E 'HOÀN TẤT|DỪNG' ~/capstone-sciver/logs/describe_tables.log; do sleep 60; done
grep -q 'DỪNG' ~/capstone-sciver/logs/describe_tables.log && { log "DỪNG: mô tả bảng thất bại"; exit 1; }
log "mô tả bảng xong"

# ---- 2) chạy thử runner
source "$HOME/miniconda3/etc/profile.d/conda.sh"; conda activate sciver-vllm
cd ~/capstone-sciver
tr -d '\r' < /mnt/d/FPTU/Capstone/test/wsl_setup/sync_code.sh | bash >> "$L" 2>&1
export SCIVER_DATA=$PWD/data/SciVer SCIVER_REPO=$PWD/third_party/SciVer TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
DEVBLK=$(ls -td ~/capstone-sciver/sciverx/runs/*table4_dev_caption*/blocks | head -1)/G1cap_bm25.jsonl
for G in "--cpu_offload_gb 7 --max_model_len 45056 --gpu_mem 0.86 --max_num_seqs 16" \
         "--cpu_offload_gb 7 --max_model_len 45056 --gpu_mem 0.80 --max_num_seqs 16"; do
  tag=$(echo "$G" | tr -c 'a-z0-9.' '_' | cut -c1-60)
  for mode in orig blk; do
    B=""; [ $mode = blk ] && B="--blocks $DEVBLK"
    OUT=outputs/smoke_table4/${tag}_$mode
    t0=$(date +%s)
    timeout 3600 python src/run_full.py --data data/SciVer/valset.json --out_dir "$OUT" --chunk 16 --limit 16 \
      --temperature 0 $G $B >> logs/smoke_table4_${tag}_$mode.log 2>&1
    rc=$?
    log "chạy thử [$G] $mode: mã $rc, $(( $(date +%s) - t0 ))s, file kết quả $( [ -f $OUT/Qwen2.5-VL-7B-Instruct.json ] && echo có || echo KHÔNG)"
    [ -f $OUT/Qwen2.5-VL-7B-Instruct.json ] && python src/score.py $OUT/Qwen2.5-VL-7B-Instruct.json >> "$L" 2>&1
  done
  # cấu hình đầu chạy được cả hai chế độ thì không cần thử cấu hình sau
  [ -f outputs/smoke_table4/${tag}_orig/Qwen2.5-VL-7B-Instruct.json ] && \
  [ -f outputs/smoke_table4/${tag}_blk/Qwen2.5-VL-7B-Instruct.json ] && { log "CẤU HÌNH GPU DÙNG ĐƯỢC: $G"; break; }
done

# ---- 3) chờ tải ảnh
until grep -q 'XONG' ~/capstone-sciver/logs/download_figures_val.log; do sleep 60; done
log "tải ảnh xong: $(tail -1 ~/capstone-sciver/logs/download_figures_val.log)"

# ---- 4) chuẩn bị kho + truy xuất
bash /mnt/d/FPTU/Capstone/test/external/sciver_pilot/scripts/job_table4_prepare.sh
log "prepare kết thúc: $(tail -2 ~/capstone-sciver/logs/table4_prepare.log | tr '\n' ' ')"
log "HẾT CHUỖI"
