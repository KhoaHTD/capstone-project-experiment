"""Chạy code SciVer GỐC (generate_response) trên valset theo từng lô, để vừa 50 GB RAM của Pod.

Vì sao: generate_response của SciVer chuẩn bị đầu vào (ảnh đã xử lý) cho CẢ TẬP rồi mới gọi llm.generate
một lần. Với 1.000 claim, engine vLLM vượt giới hạn 50 GB RAM của Pod A40 và bị hệ thống giết
(oom_kill, 16/12/2026). Script này gọi đúng generate_response đó, nhưng mỗi lần một lô (mặc định 50 claim),
giống src/run_full.py ở máy nhà.

Giữ nguyên so với code gốc: prompt CoT, max_tokens, hàm chuẩn bị đầu vào, các tham số LLM(...) của SciVer.
Khác (ghi vào báo cáo):
  - chạy theo lô --chunk claim (gốc: 1 lần cho cả tập). Ở temperature 0, thứ tự/kích thước lô có thể làm
    vài câu trả lời khác chút do tính toán số thực trên GPU; máy nhà cũng chạy theo lô 50 nên cùng điều kiện;
  - mô hình chỉ nạp 1 lần, dùng lại cho mọi lô (LLM(...) được gọi với đúng tham số của SciVer);
  - --temperature: bỏ trống = GENERATION_TEMPERATURE của SciVer (1.0, như main.py);
  - --revision: ghim bản model (bỏ trống = không ghim, như code gốc).
Mỗi lô xong được ghi ra <out_dir>/chunks/; chạy lại thì bỏ qua lô đã có (Pod chết giữa chừng không mất).

    python run_chunked.py --sciver-dir .../third_party/SciVer --data .../SciVer/valset.json \
        --out .../responses/Qwen2.5-VL-7B-Instruct.json --temperature 0 --revision cc594898...
"""

from __future__ import annotations

import argparse
import importlib.metadata as md
import json
import os
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

MODEL = "Qwen/Qwen2.5-VL-7B-Instruct"
SCIVER_COMMIT = "0a97282dec3f500e0b10d12ea4d3b3eaf19993e3"


def log(msg: str) -> None:
    print(f"[{datetime.now():%H:%M:%S}] [lô] {msg}", flush=True)


def ram_gb() -> str:
    """RAM Pod đang dùng / giới hạn (cgroup v2), để thấy sớm nếu sắp hết."""
    try:
        cur = int(Path("/sys/fs/cgroup/memory.current").read_text())
        mx = Path("/sys/fs/cgroup/memory.max").read_text().strip()
        mx = f"{int(mx) / 1e9:.0f}" if mx.isdigit() else mx
        return f"RAM {cur / 1e9:.1f}/{mx} GB"
    except (OSError, ValueError):
        return "RAM ?"


def versions() -> dict:
    out = {"python": sys.version.split()[0]}
    for p in ("vllm", "torch", "transformers"):
        try:
            out[p] = md.version(p)
        except md.PackageNotFoundError:
            out[p] = None
    try:
        out["gpu"] = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total,driver_version",
                                     "--format=csv,noheader"], capture_output=True, text=True,
                                    check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        out["gpu"] = None
    return out


def main(argv: list[str] | None = None, llm_factory=None) -> int:
    """llm_factory: chỉ dùng khi kiểm thử (thay vllm.LLM bằng mô hình giả). Chạy thật thì để None."""
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--sciver-dir", required=True)
    ap.add_argument("--data", required=True, help="valset.json (đường dẫn trong file tính từ thư mục SciVer)")
    ap.add_argument("--out", required=True, help="file JSON kết quả, như main.py ghi")
    ap.add_argument("--temperature", type=float, default=None, help="bỏ trống = 1.0 như code gốc")
    ap.add_argument("--revision", default="", help="ghim bản model; bỏ trống = không ghim")
    ap.add_argument("--chunk", type=int, default=50)
    ap.add_argument("--seed", type=int, default=None,
                    help="seed của vLLM; bỏ trống = mặc định của vLLM (0.9.0.1 ghi seed=0), như code gốc")
    ap.add_argument("--model", default=MODEL)
    a = ap.parse_args(argv)

    sciver = Path(a.sciver_dir).resolve()
    if llm_factory is None:
        head = subprocess.run(["git", "-C", str(sciver), "rev-parse", "HEAD"],
                              capture_output=True, text=True).stdout.strip()
        if head != SCIVER_COMMIT:
            log(f"LỖI: SciVer phải ở commit {SCIVER_COMMIT[:7]}, đang ở {head[:7] or '?'}")
            return 2
    out = Path(a.out).resolve()
    if out.exists():
        log(f"đã có {out}, bỏ qua. Xóa file này nếu muốn chạy lại.")
        return 0
    data_path = Path(a.data).resolve()
    data = json.loads(data_path.read_text(encoding="utf-8"))
    chunk_dir = out.parent.parent / "chunks"
    chunk_dir.mkdir(parents=True, exist_ok=True)
    chunks = [data[i:i + a.chunk] for i in range(0, len(data), a.chunk)]

    # Nạp mô hình đúng 1 lần: SciVer gọi LLM(...) mỗi lần chuẩn bị đầu vào, nên lần đầu tạo, các lần sau dùng lại.
    import vllm
    real_llm = llm_factory or vllm.LLM
    cache: dict = {}

    def llm_once(*args, **kw):
        if "llm" not in cache:
            if a.revision:
                kw.setdefault("revision", a.revision)
            if a.seed is not None:
                kw["seed"] = a.seed
            log(f"nạp mô hình, tham số: { {k: v for k, v in kw.items() if k != 'model'} }")
            t = time.time()
            cache["llm"] = real_llm(*args, **kw)
            cache["load_sec"] = round(time.time() - t, 1)
            log(f"nạp xong sau {cache['load_sec']}s, {ram_gb()}")
        return cache["llm"]

    vllm.LLM = llm_once
    os.chdir(sciver)  # code SciVer dùng đường dẫn tương đối (model_inference/..., ./SciVer/...)
    sys.path.insert(0, str(sciver))
    import utils.vllm_input_preparation as vip  # noqa: E402
    vip.LLM = llm_once  # module này đã 'from vllm import LLM' lúc import
    from model_inference.vllm_inference import generate_response  # noqa: E402
    from utils.constant import COT_PROMPT, GENERATION_TEMPERATURE, MAX_TOKENS  # noqa: E402

    temp = GENERATION_TEMPERATURE if a.temperature is None else a.temperature
    done = sum((chunk_dir / f"chunk_{i:04d}.json").exists() for i in range(len(chunks)))
    log(f"{len(data)} claim, {len(chunks)} lô x {a.chunk}, đã xong {done} lô; T={temp}, max_tokens={MAX_TOKENS}, "
        f"revision={a.revision or 'không ghim'}, seed={a.seed if a.seed is not None else 'mặc định'}")
    t_all = time.time()
    for i, batch in enumerate(chunks):
        f = chunk_dir / f"chunk_{i:04d}.json"
        if f.exists():
            continue
        t = time.time()
        tmp = f.with_suffix(".tmp")
        qs = [dict(q) for q in batch]
        generate_response(model_name=a.model, prompt=COT_PROMPT, queries=qs, output_path=str(tmp), n=1,
                          temperature=temp)
        os.replace(tmp, f)  # chỉ coi là xong khi đã ghi trọn file
        dt = time.time() - t
        n_done = sum((chunk_dir / f"chunk_{j:04d}.json").exists() for j in range(len(chunks)))
        log(f"lô {i + 1}/{len(chunks)} xong trong {dt / 60:.1f} phút | tổng {n_done}/{len(chunks)} lô | {ram_gb()}")

    # Gộp theo đúng thứ tự valset, kiểm đủ và đúng claim
    res = []
    for i in range(len(chunks)):
        res += json.loads((chunk_dir / f"chunk_{i:04d}.json").read_text(encoding="utf-8"))
    if len(res) != len(data) or any(r.get("claim") != d.get("claim") for r, d in zip(res, data)):
        log(f"LỖI: gộp lô ra {len(res)} dòng, cần {len(data)} và đúng thứ tự claim")
        return 3
    missing = sum(not isinstance(r.get("response"), str) for r in res)
    if missing:
        log(f"LỖI: {missing} claim không có câu trả lời")
        return 3
    out.parent.mkdir(parents=True, exist_ok=True)
    json.dump(res, open(out, "w", encoding="utf-8"), indent=4, ensure_ascii=False)
    meta = {"script": "runpod/run_chunked.py", "sciver_commit": SCIVER_COMMIT, "model": a.model,
            "revision": a.revision or None, "n": len(res), "data": str(data_path),
            "generation": {"temperature": temp, "max_tokens": MAX_TOKENS, "prompt": "COT_PROMPT gốc",
                           "seed": a.seed if a.seed is not None else "không đặt (mặc định vLLM, như code gốc)",
                           "calls": f"generate_response theo lô {a.chunk} claim (gốc: 1 lần cho cả tập)"},
            "load_sec": cache.get("load_sec"), "elapsed_sec_this_session": round(time.time() - t_all, 1),
            "env": versions(), "date_finished": datetime.now().isoformat(timespec="seconds")}
    (out.parent.parent / "run_meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1), encoding="utf-8")
    log(f"xong: {len(res)} claim -> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
