"""Chạy code vLLM gốc của SciVer với tham số bộ nhớ bổ sung, không sửa repo gốc.
python src/run_vllm_patched.py --data <file> --max_num 5 --out_dir outputs/qwen7b_smoke --cpu_offload_gb 7
(Theo AGENT_SETUP.md mục 9.)"""
import argparse, json, os, subprocess, sys, time
from datetime import datetime
from pathlib import Path

p = argparse.ArgumentParser()
p.add_argument("--data", required=True)
p.add_argument("--model", default="Qwen/Qwen2.5-VL-7B-Instruct")
p.add_argument("--max_num", type=int, default=5)
p.add_argument("--out_dir", required=True)
p.add_argument("--cpu_offload_gb", type=float, default=7)
p.add_argument("--max_model_len", type=int, default=16384)
p.add_argument("--gpu_mem", type=float, default=0.90)
p.add_argument("--max_num_seqs", type=int, default=8)
p.add_argument("--quantization", default=None, help="vd: fp8 (khác paper, phải ghi vào báo cáo)")
p.add_argument("--seed", type=int, default=None, help="code gốc KHÔNG dùng seed; chỉ đặt khi cần")
p.add_argument("--force_pin_memory", action="store_true",
               help="WSL: vLLM tự tắt pinned memory nên V1 cpu-offload bị chặn. Đã kiểm tra WSL pin được 7 GB "
                    "(wsl_setup/11_pin_test.py) -> ép bật lại. Engine chạy cùng tiến trình để bản vá có hiệu lực.")
p.add_argument("--vit_attn", default=None, choices=[None, "sdpa"],
               help="Blackwell: xFormers của vLLM 0.10.2 gọi kernel FA3 (Hopper) cho phần mã hóa ảnh -> lỗi trên sm_120. "
                    "'sdpa' ép phần ảnh dùng torch SDPA (cùng phép tính). Phần sinh chữ không đổi.")
a = p.parse_args()

if a.force_pin_memory or a.vit_attn:
    os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"  # bản vá chỉ có hiệu lực khi engine chạy cùng tiến trình

if a.force_pin_memory:
    os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"  # phải đặt trước khi tạo LLM

sys.path.insert(0, str(Path(__file__).parent))
from sciver_compat import resolve, SCIVER_REPO  # noqa: E402

data = json.load(open(a.data, encoding="utf-8"))
data = data if isinstance(data, list) else list(data.values())
if a.max_num > 0:
    data = data[: a.max_num]
for q in data:  # đổi sang đường dẫn tuyệt đối trước khi chdir
    q["paper_path"] = resolve(q["paper_path"])
    for k in ("image_path", "item1_path", "item2_path"):
        if k in q:
            q[k] = resolve(q[k])
out_dir = Path(a.out_dir).resolve(); out_dir.mkdir(parents=True, exist_ok=True)

import vllm  # noqa: E402
_LLM, _SP = vllm.LLM, vllm.SamplingParams

if a.force_pin_memory:
    from vllm.platforms import interface as _pi
    from vllm.platforms import current_platform as _cp
    _pi.Platform.is_pin_memory_available = classmethod(lambda cls: True)
    type(_cp).is_pin_memory_available = classmethod(lambda cls: True)
    print("[patch] is_pin_memory_available -> True (WSL)")

if a.vit_attn == "sdpa":
    from vllm.platforms import current_platform as _cp2
    from vllm.platforms.interface import _Backend
    type(_cp2).get_vit_attn_backend = classmethod(lambda cls, support_fa=False: _Backend.TORCH_SDPA)
    print("[patch] ViT attention backend -> TORCH_SDPA")


def LLM_patched(*args, **kw):
    kw.setdefault("max_model_len", a.max_model_len)
    kw["gpu_memory_utilization"] = a.gpu_mem
    kw["max_num_seqs"] = a.max_num_seqs
    if a.cpu_offload_gb > 0:
        kw["cpu_offload_gb"] = a.cpu_offload_gb
    if a.quantization:
        kw["quantization"] = a.quantization
    print("[patch] LLM kwargs:", {k: v for k, v in kw.items() if k != "model"})
    return _LLM(*args, **kw)


def SP_patched(*args, **kw):
    if a.seed is not None:
        kw.setdefault("seed", a.seed)
    return _SP(*args, **kw)


vllm.LLM, vllm.SamplingParams = LLM_patched, SP_patched  # phải vá TRƯỚC khi import code SciVer

os.chdir(SCIVER_REPO)          # code SciVer dùng đường dẫn tương đối
sys.path.insert(0, str(SCIVER_REPO))
from utils.constant import COT_PROMPT  # noqa: E402
from model_inference.vllm_inference import generate_response  # noqa: E402

t0 = time.time()
out_file = out_dir / f"{a.model.split('/')[-1]}.json"
generate_response(model_name=a.model, prompt=COT_PROMPT, queries=data, output_path=str(out_file), n=1)
elapsed = time.time() - t0
meta = {"model": a.model, "data": a.data, "n": len(data), "elapsed_sec": round(elapsed, 1),
        "sec_per_sample": round(elapsed / max(len(data), 1), 2), "cpu_offload_gb": a.cpu_offload_gb,
        "max_model_len": a.max_model_len, "gpu_mem": a.gpu_mem, "max_num_seqs": a.max_num_seqs,
        "quantization": a.quantization, "seed": a.seed, "vllm": vllm.__version__,
        "force_pin_memory": a.force_pin_memory, "vit_attn": a.vit_attn,
        "sciver_commit": subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip(),
        "date": datetime.now().isoformat(timespec="seconds")}
json.dump(meta, open(out_dir / "meta.json", "w"), indent=2)
print(json.dumps(meta, indent=2))
