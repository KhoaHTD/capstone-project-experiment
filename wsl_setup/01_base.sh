#!/usr/bin/env bash
# Giai đoạn 1–3 (không cần sudo): Miniconda, thư mục dự án, repo SciVer gốc, chép dataset từ ổ D.
set -euo pipefail
LOG() { echo "[$(date +%H:%M:%S)] $*"; }

# 1) Miniconda
if [ ! -x "$HOME/miniconda3/bin/conda" ]; then
  LOG "Tải Miniconda"
  cd ~ && wget -q https://repo.anaconda.com/miniconda/Miniconda3-latest-Linux-x86_64.sh -O miniconda.sh
  bash miniconda.sh -b -p "$HOME/miniconda3" && rm miniconda.sh
  "$HOME/miniconda3/bin/conda" init bash >/dev/null
fi
"$HOME/miniconda3/bin/conda" --version

# 2) Thư mục dự án + repo gốc (submodule, không sửa)
mkdir -p ~/capstone-sciver && cd ~/capstone-sciver
[ -d .git ] || git init -q
if [ ! -d third_party/SciVer/.git ] && [ ! -f third_party/SciVer/.git ]; then
  LOG "Thêm submodule SciVer"
  git submodule add -q https://github.com/QDRhhhh/SciVer.git third_party/SciVer
fi
mkdir -p data src scripts outputs logs cache configs
git -C third_party/SciVer rev-parse HEAD | tee outputs/sciver_commit.txt

cat > .gitignore <<'EOF'
data/
cache/
outputs/
logs/
.env
__pycache__/
EOF

# 3) Dataset: chép từ bản đã tải trên Windows (bỏ .git)
SRC=/mnt/d/FPTU/Capstone/test/data/SciVer
DST=~/capstone-sciver/data/SciVer
mkdir -p "$DST"
LOG "Chép dataset từ $SRC"
cp -r "$SRC/papers" "$SRC/images" "$DST/"
cp "$SRC/valset.json" "$SRC/testset.json" "$SRC/README.md" "$DST/"
git -C "$SRC" rev-parse HEAD | tee outputs/dataset_commit.txt
LOG "papers: $(ls "$DST/papers" | wc -l) | images: $(ls "$DST/images" | wc -l)"
du -sh "$DST"
# kiểm tra không còn file con trỏ LFS
if grep -l "^version https://git-lfs" "$DST"/*.json 2>/dev/null; then echo "CẢNH BÁO: còn file con trỏ LFS"; fi
LOG "Xong 01_base.sh"
