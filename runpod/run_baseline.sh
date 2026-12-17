#!/usr/bin/env bash
# Baseline SciVer GỐC trên toàn bộ 1.000 claim validation, máy thuê (vLLM 0.9.0.1, Qwen2.5-VL-7B).
# Chạy sau setup.sh, trong tmux, lần lượt:
#   RUN=t0 bash /workspace/run_baseline.sh   temperature 0
#   RUN=t1 bash /workspace/run_baseline.sh   temperature 1.0 như main.py gốc
#   RUN=t1_s1, RUN=t1_s2 ...                 t1 lặp lại với seed 1, 2 (run_queue.sh chạy nối đuôi)
# Cần /workspace/run_chunked.py. Kết quả ở /workspace/results/<RUN>/ (trên ổ mạng, xóa Pod không mất).
# Bị ngắt giữa chừng thì chạy lại đúng lệnh cũ: các lô đã xong ở <RUN>/chunks/ được giữ.
#
# Khác code gốc (ghi vào báo cáo):
#   Cả hai: gọi đúng hàm generate_response mà main.py gọi (cùng prompt CoT, max_tokens 10240, cùng LLM(...)),
#       nhưng theo lô 50 claim (run_chunked.py), mô hình nạp 1 lần. Code gốc chạy cả tập một lần, trên Pod
#       A40 (50 GB RAM) thì engine bị giết vì hết RAM (16/12/2026). Máy nhà cũng chạy theo lô 50.
#   t0: temperature=0 (main.py không có tham số này) và ghim bản model cc594898 (bản mới nhất hiện cũng là bản này).
#   t1: temperature 1.0 của SciVer, không ghim bản model (đúng code gốc); setup.sh đã kiểm bản mới nhất = cc594898.
#   Cả hai: dữ liệu HF đặt ở <SciVer>/SciVer như README ("git clone .../datasets/chengyewang/SciVer"),
#   nhưng chỉ tải phần validation (không có testset trên máy thuê).
set -euo pipefail

RUN=${RUN:?Đặt RUN=t0 hoặc RUN=t1}
WS=${WS:-/workspace}
REPO=$WS/sciver_pilot_x1
SCIVER=$REPO/third_party/SciVer
DATA=$REPO/data/raw/SciVer
OUT=$WS/results/$RUN
RESP=$OUT/responses             # chỉ chứa file câu trả lời, để acc_evaluation.py đọc
MODEL=Qwen/Qwen2.5-VL-7B-Instruct
SCIVER_COMMIT=0a97282dec3f500e0b10d12ea4d3b3eaf19993e3
die() { echo "LỖI: $*" >&2; exit 1; }

# shellcheck disable=SC1091
source $WS/env.sh
[ "$(git -C "$SCIVER" rev-parse HEAD)" = "$SCIVER_COMMIT" ] || die "SciVer không ở commit 0a97282"
[ -f "$DATA/valset.json" ] || die "thiếu $DATA/valset.json (chạy setup.sh trước)"
[ -e "$SCIVER/SciVer" ] || ln -s "$DATA" "$SCIVER/SciVer"

mkdir -p "$RESP"
exec > >(tee -a "$OUT/run.log") 2>&1
echo "=== [$(date '+%F %T')] RUN=$RUN"
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader

# Kiểm dữ liệu: đủ 1.000 claim và mọi file mà code gốc mở (đường dẫn './SciVer/...' tính từ thư mục SciVer)
( cd "$SCIVER" && python - <<'EOF'
import json, os
q = json.load(open("SciVer/valset.json"))
assert len(q) == 1000, len(q)
keys = ("paper_path", "image_path", "item1_path", "item2_path")
miss = [x[k] for x in q for k in keys if k in x and not os.path.isfile(x[k])]
print(f"valset: {len(q)} claim, thiếu {len(miss)} file", miss[:3])
assert not miss
EOF
)

if [ -f "$RESP/Qwen2.5-VL-7B-Instruct.json" ]; then
  echo "Đã có $RESP/Qwen2.5-VL-7B-Instruct.json, bỏ qua bước chạy (xóa file nếu muốn chạy lại)."
else
  # như scripts/vllm_large.sh của SciVer, trừ 2 biến tắt log của vLLM (VLLM_CONFIGURE_LOGGING=0,
  # VLLM_LOGGING_LEVEL=ERROR): giữ log INFO để thấy max_seq_len, dtype, bộ nhớ KV mà vLLM thật sự dùng.
  # Log không ảnh hưởng kết quả.
  export PYTHONWARNINGS="ignore::UserWarning" TOKENIZERS_PARALLELISM=false
  START=$(date +%s)
  # Chạy theo lô 50 claim (run_chunked.py): chạy cả tập một lần như code gốc thì engine vượt 50 GB RAM
  # của Pod và bị giết (oom_kill, 16/12/2026). Lô nào xong được lưu ở $OUT/chunks/, chạy lại thì làm tiếp.
  case "$RUN" in
    t0) TEMP_ARGS=(--temperature 0 --revision cc594898137f460bfe9f0759e9844b3ce807cfb5) ;;
    t1) TEMP_ARGS=() ;;   # temperature 1.0 của SciVer, không ghim bản model, như main.py
    t1_s[0-9]*) TEMP_ARGS=(--seed "${RUN#t1_s}") ;;   # t1 lặp lại, chỉ đổi seed của vLLM (t1 dùng mặc định 0)
    *) die "RUN phải là t0, t1 hoặc t1_s<số> (vd t1_s1)" ;;
  esac
  python "$WS/run_chunked.py" --sciver-dir "$SCIVER" --data "$SCIVER/SciVer/valset.json" \
      --out "$RESP/Qwen2.5-VL-7B-Instruct.json" --chunk "${CHUNK:-50}" "${TEMP_ARGS[@]}"
  echo "Thời gian chạy: $(( ($(date +%s) - START) / 60 )) phút"
fi

# Chấm bằng acc_evaluation.py gốc (cách chấm gốc: có chữ 'yes' là Entailed). Chấm chặt làm ở máy nhà.
( cd "$SCIVER" && python acc_evaluation.py --output_dir "$RESP" --eval_dir "$OUT/eval" )
echo "Accuracy (cách chấm gốc):"; cat "$OUT/eval/responses/Qwen2.5-VL-7B-Instruct.json"

# Lưu thông tin để ghi báo cáo
{
  echo "date: $(date -Iseconds)"
  echo "sciver_commit: $(git -C "$SCIVER" rev-parse HEAD)"
  echo "sciver_pilot_commit: $(git -C "$REPO" rev-parse HEAD)"
  echo "gpu: $(nvidia-smi --query-gpu=name,driver_version --format=csv,noheader)"
  python -c "import importlib.metadata as m; [print(p+':', m.version(p)) for p in ('vllm','torch','transformers','openai')]"
} > "$OUT/meta.txt"
uv pip freeze --python "$WS/envs/sciver/bin/python" > "$OUT/pip_freeze.txt" 2>/dev/null || true
echo "=== [$(date '+%F %T')] XONG RUN=$RUN -> $OUT"
