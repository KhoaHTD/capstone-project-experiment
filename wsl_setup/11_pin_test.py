"""Kiểm tra WSL có cấp pinned memory đủ lớn và UVA (GPU đọc thẳng RAM) chạy được không — điều kiện của cpu-offload trong vLLM V1."""
import time, torch
from vllm import _custom_ops  # noqa: F401  (nạp kernel get_cuda_view_from_cpu_tensor)

for gb in (1, 4, 7, 9):
    try:
        t0 = time.time()
        x = torch.empty(int(gb * 1024**3 // 2), dtype=torch.bfloat16, pin_memory=True)
        x.fill_(1)
        v = torch.ops._C.get_cuda_view_from_cpu_tensor(x[: 1024 * 1024])
        s = float(v.float().sum())
        print(f"pin {gb} GB: OK ({time.time()-t0:.1f}s) | UVA sum={s:.0f}")
        del x, v
    except Exception as e:  # noqa: BLE001
        print(f"pin {gb} GB: LỖI {type(e).__name__}: {str(e)[:150]}")
        break
