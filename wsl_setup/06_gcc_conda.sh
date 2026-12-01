#!/usr/bin/env bash
# Triton cần trình biên dịch C. Cài gcc/g++ từ conda-forge vào sciver-gpu (không cần sudo).
set -uo pipefail
source "$HOME/miniconda3/etc/profile.d/conda.sh"
conda install -y -q -n sciver-gpu -c conda-forge --override-channels gcc gxx 2>&1 | tail -3
conda activate sciver-gpu
which gcc && gcc --version | head -1
ls /usr/lib/wsl/lib/libcuda.so* 2>/dev/null | head -2
