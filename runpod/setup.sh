#!/usr/bin/env bash
# Cài máy thuê Runpod cho thí nghiệm SciVer: vLLM 0.9.0.1 (như paper), Qwen2.5-VL-7B, chỉ dữ liệu validation.
# Chạy trên Pod:  bash /workspace/setup.sh      (chạy lại được; bước nào xong thì bỏ qua)
# Cần có sẵn cạnh file này: requirements-vllm0901.lock.txt, prep_ketqua.tar.gz
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
WS=/workspace
ENV_DIR=$WS/envs/sciver
REPO=$WS/sciver_pilot_x1
REPO_URL=https://github.com/minhvuong0909/sciver_pilot.git
REPO_BRANCH=exp/configs-x1-g1-exclude-list
REPO_COMMIT=9b3294b                       # cấu hình máy thuê T=0 + danh sách loại H2 (chưa vào main)
SCIVER_COMMIT=0a97282dec3f500e0b10d12ea4d3b3eaf19993e3
MODEL=Qwen/Qwen2.5-VL-7B-Instruct
MODEL_REV=cc594898137f460bfe9f0759e9844b3ce807cfb5
VALSET_SHA=3b62b78cfab1863252014ab410ddaa8499724208fc19718cc1ed01df89c897d3   # bản trên Hugging Face (máy Khoa cùng nội dung, chỉ khác ký tự xuống dòng)

step() { echo; echo "=== [$(date '+%F %T')] $*"; }
die()  { echo "LỖI: $*" >&2; exit 1; }

step "1/7 Kiểm máy"
command -v nvidia-smi >/dev/null || die "không thấy GPU"
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv
[ -d "$WS" ] || die "không có $WS (Pod chưa gắn volume)"
mountpoint -q "$WS" || die "$WS không phải ổ gắn ngoài; dữ liệu sẽ mất khi tắt Pod"
df -h "$WS" | tail -1
[ -f "$HERE/requirements-vllm0901.lock.txt" ] || die "thiếu requirements-vllm0901.lock.txt cạnh setup.sh"

step "2/7 tmux, git, uv"
if ! command -v tmux >/dev/null || ! command -v git >/dev/null; then
  apt-get update -qq && DEBIAN_FRONTEND=noninteractive apt-get install -y -qq tmux git
fi
command -v uv >/dev/null || python3 -m pip install -q uv || python3 -m pip install -q --break-system-packages uv

# Mọi thứ cần giữ nằm trong /workspace; cache tải gói để ở ổ tạm cho nhanh.
cat > "$WS/env.sh" <<EOF
export HF_HOME=$WS/hf_cache
export UV_PYTHON_INSTALL_DIR=$WS/python
export TOKENIZERS_PARALLELISM=false
export HF_HUB_ENABLE_HF_TRANSFER=0
if [ -f $ENV_DIR/bin/activate ]; then source $ENV_DIR/bin/activate; fi
EOF
# shellcheck disable=SC1091
source "$WS/env.sh"
export UV_LINK_MODE=copy UV_PYTHON_PREFERENCE=only-managed   # Python cũng nằm trong /workspace, Pod mới vẫn dùng được
unset PIP_CONSTRAINT UV_SYSTEM_PYTHON || true
git config --global --add safe.directory "*"   # ổ mạng có thể mang chủ sở hữu khác root

step "3/7 Python 3.10 và vLLM 0.9.0.1 (theo file khóa phiên bản)"
[ -x "$ENV_DIR/bin/python" ] || uv venv --python 3.10 --seed "$ENV_DIR"
# shellcheck disable=SC1091
source "$WS/env.sh"
uv pip install --python "$ENV_DIR/bin/python" -r "$HERE/requirements-vllm0901.lock.txt"

step "4/7 Repo sciver_pilot ($REPO_COMMIT) và SciVer gốc"
[ -d "$REPO/.git" ] || git clone -q -b "$REPO_BRANCH" "$REPO_URL" "$REPO"
git -C "$REPO" checkout -q "$REPO_COMMIT"
uv pip install --python "$ENV_DIR/bin/python" --no-deps -e "$REPO"
cd "$REPO"
[ -d third_party/SciVer/.git ] || git clone -q https://github.com/QDRhhhh/SciVer third_party/SciVer
git -C third_party/SciVer checkout -q "$SCIVER_COMMIT"
echo "sciver_pilot: $(git rev-parse --short HEAD) | SciVer: $(git -C third_party/SciVer rev-parse --short HEAD)"

step "5/7 Dữ liệu validation (không tải testset)"
python scripts/download_sciver_val.py --root data/raw/SciVer --images
echo "$VALSET_SHA  data/raw/SciVer/valset.json" | sha256sum -c - || die "valset.json khác bản nhóm đã dùng"
if [ ! -f data/processed/validation/tables/G1.jsonl ]; then
  [ -f "$HERE/prep_ketqua.tar.gz" ] || die "thiếu prep_ketqua.tar.gz cạnh setup.sh"
  tar --no-same-owner -xzf "$HERE/prep_ketqua.tar.gz" -C "$REPO"
fi
sha256sum -c - <<'EOF' || die "dữ liệu prep khác bản ở máy Khoa"
1310424f78c5bde6d4515d3b0d93a4e7b4ed5372aba424e0cede7198cf2760cb  data/processed/validation/gold.jsonl
f4b904edf7f67a01a5b58fc4f7aaa20d30675de82226d7dd1360e23cd73e42e7  data/processed/validation/claims_input.jsonl
093562713a7dadb64dadc4d283cafb1574ba3263a56b7086f8f2c086b7db502a  data/processed/validation/tables/G1.jsonl
EOF

step "6/7 Model Qwen2.5-VL-7B (khoảng 16 GB)"
huggingface-cli download "$MODEL" --revision "$MODEL_REV" >/dev/null
# Code gốc và tokenizer gọi model theo tên, không ghim bản: kiểm bản mới nhất có còn là bản nhóm dùng không.
python - "$MODEL" "$MODEL_REV" <<'EOF'
import sys
from huggingface_hub import HfApi
sha = HfApi().model_info(sys.argv[1]).sha
print("bản model mới nhất:", sha, "(trùng bản nhóm dùng)" if sha == sys.argv[2] else "*** KHÁC bản nhóm dùng, báo lại trước khi chạy ***")
EOF

step "7/7 Kiểm cài đặt"
python - <<'EOF'
import importlib.metadata as m, torch
want = {"vllm": "0.9.0.1", "torch": "2.7.0", "transformers": "4.51.3"}
bad = []
for p, v in want.items():
    got = m.version(p).split("+")[0]
    print(f"{p:13} {got}")
    if got != v:
        bad.append(p)
print("CUDA:", torch.cuda.is_available(), "|", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "-")
assert not bad and torch.cuda.is_available(), f"sai phiên bản {bad} hoặc torch không thấy GPU"
import vllm  # noqa: F401  (thử nạp thư viện)
EOF
uv pip freeze --python "$ENV_DIR/bin/python" > "$WS/pip_freeze_$(date +%Y%m%d).txt"
echo; echo "XONG. Mỗi lần vào máy, gõ:  source $WS/env.sh && cd $REPO"
