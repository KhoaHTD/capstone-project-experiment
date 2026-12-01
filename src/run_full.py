"""E0 baseline: chạy Qwen2.5-VL-7B bằng code vLLM GỐC của SciVer trên toàn bộ một file dữ liệu, theo lô, chạy tiếp được.

python src/run_full.py --data data/SciVer/valset.json --out_dir outputs/e0_qwen7b/val

- Mỗi lô (mặc định 50 mẫu) gọi đúng generate_response của SciVer -> prompt CoT, temperature 1.0, max_tokens 10240 giữ nguyên.
- Mô hình chỉ nạp 1 lần (LLM được cache trong bản vá), lô đã có file thì bỏ qua (chạy lại an toàn).
- Lô lỗi -> chạy lại từng mẫu; mẫu vẫn lỗi được ghi response=None + trường run_error (chấm gốc tính là sai).
- Khác biệt môi trường (vLLM 0.10.2, cpu-offload, pin memory WSL, ViT SDPA) được ghi vào run_meta.json.
"""
import argparse, json, os, subprocess, sys, time, traceback
from datetime import datetime
from pathlib import Path

p = argparse.ArgumentParser()
p.add_argument("--data", required=True)
p.add_argument("--out_dir", required=True)
p.add_argument("--model", default="Qwen/Qwen2.5-VL-7B-Instruct")
p.add_argument("--chunk", type=int, default=50)
p.add_argument("--limit", type=int, default=0, help="0 = toàn bộ file")
p.add_argument("--cpu_offload_gb", type=float, default=7)
p.add_argument("--max_model_len", type=int, default=16384)
p.add_argument("--gpu_mem", type=float, default=0.90)
p.add_argument("--max_num_seqs", type=int, default=8)
p.add_argument("--quantization", default=None)
p.add_argument("--temperature", type=float, default=None,
               help="Mặc định: GENERATION_TEMPERATURE của SciVer (1.0). Khuôn Table 4 của nhóm dùng 0.")
p.add_argument("--blocks", default=None,
               help="JSONL {claim_id|idx, block}: bằng chứng tìm thêm, nối vào CUỐI phần Context của prompt gốc")
p.add_argument("--max_num_batched_tokens", type=int, default=None)
a = p.parse_args()

os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"  # các bản vá dưới đây chỉ có hiệu lực khi engine chạy cùng tiến trình
sys.path.insert(0, str(Path(__file__).parent))
from sciver_compat import resolve, SCIVER_REPO  # noqa: E402

data_path = Path(a.data).resolve()
data = json.load(open(data_path, encoding="utf-8"))
data = data if isinstance(data, list) else list(data.values())
if a.limit > 0:
    data = data[: a.limit]
BLOCKS = {}
if a.blocks:
    for line in open(a.blocks, encoding="utf-8"):
        if line.strip():
            b = json.loads(line)
            BLOCKS[int(b["idx"])] = b["block"]
for i, q in enumerate(data):
    q["_idx"] = i  # vị trí trong file gốc, để ghép lại đúng thứ tự
    if a.blocks:
        q["_retrieved_block"] = BLOCKS[i]  # thiếu khối cho mẫu nào thì dừng ngay (KeyError)
    q["paper_path"] = resolve(q["paper_path"])
    for k in ("image_path", "item1_path", "item2_path"):
        if k in q:
            q[k] = resolve(q[k])
out_dir = Path(a.out_dir).resolve()
(out_dir / "chunks").mkdir(parents=True, exist_ok=True)
LOG = open(out_dir / "progress.log", "a", encoding="utf-8")


def log(msg):
    line = f"[{datetime.now().isoformat(timespec='seconds')}] {msg}"
    print(line, flush=True)
    LOG.write(line + "\n"); LOG.flush()


# ---------------- Bản vá môi trường (không sửa vLLM / repo gốc) ----------------
import vllm  # noqa: E402
from vllm.platforms import current_platform as _cp  # noqa: E402
from vllm.platforms import interface as _pi  # noqa: E402
from vllm.platforms.interface import _Backend  # noqa: E402

_pi.Platform.is_pin_memory_available = classmethod(lambda cls: True)          # WSL: đã kiểm tra pin được 7 GB
type(_cp).is_pin_memory_available = classmethod(lambda cls: True)
type(_cp).get_vit_attn_backend = classmethod(lambda cls, support_fa=False: _Backend.TORCH_SDPA)  # FA3 Hopper lỗi trên sm_120

_LLM = vllm.LLM
_CACHED = {}


def LLM_patched(*args, **kw):
    if "llm" in _CACHED:
        return _CACHED["llm"]
    kw.setdefault("max_model_len", a.max_model_len)
    kw["gpu_memory_utilization"] = a.gpu_mem
    kw["max_num_seqs"] = a.max_num_seqs
    if a.cpu_offload_gb > 0:
        kw["cpu_offload_gb"] = a.cpu_offload_gb
    if a.quantization:
        kw["quantization"] = a.quantization
    if a.max_num_batched_tokens:
        kw["max_num_batched_tokens"] = a.max_num_batched_tokens
    if a.blocks:
        kw["limit_mm_per_prompt"] = {"image": 2}  # khối tìm thêm là chữ, số ảnh vẫn như gốc
    log(f"[patch] Nạp mô hình, kwargs: { {k: v for k, v in kw.items() if k != 'model'} }")
    t0 = time.time()
    _CACHED["llm"] = _LLM(*args, **kw)
    _CACHED["load_sec"] = round(time.time() - t0, 1)
    log(f"[patch] Nạp xong sau {_CACHED['load_sec']}s")
    return _CACHED["llm"]


vllm.LLM = LLM_patched  # phải vá TRƯỚC khi import code SciVer

os.chdir(SCIVER_REPO)
sys.path.insert(0, str(SCIVER_REPO))
from utils.constant import COT_PROMPT, GENERATION_TEMPERATURE  # noqa: E402
import utils.vllm_input_preparation as _vip  # noqa: E402
_vip.LLM = LLM_patched  # module này đã 'from vllm import LLM' lúc import
from model_inference.vllm_inference import generate_response  # noqa: E402

TEMPERATURE = GENERATION_TEMPERATURE if a.temperature is None else a.temperature

# ---- Khuôn Table 4: nối khối bằng chứng tìm thêm vào cuối Context của prompt gốc (template giữ nguyên).
# prepare_qa_text_input (input_processing) gọi prepare_context theo tên toàn cục -> vá prepare_context để
# thêm khối của query đang dựng; vá prepare_qa_text_input trong vllm_input_preparation để biết query nào.
if a.blocks:
    import utils.input_processing as _ip  # noqa: E402
    _orig_ctx, _orig_qa = _ip.prepare_context, _vip.prepare_qa_text_input
    _CUR = {"block": ""}

    def _ctx_patched(paper_path, section_list):
        return _orig_ctx(paper_path, section_list) + _CUR["block"]

    def _qa_patched(model_name, query, prompt):
        _CUR["block"] = query.get("_retrieved_block") or ""
        try:
            return _orig_qa(model_name, query, prompt)
        finally:
            _CUR["block"] = ""

    _ip.prepare_context = _ctx_patched
    _vip.prepare_qa_text_input = _qa_patched


def run_batch(batch, out_file):
    """Gọi đúng generate_response của SciVer cho 1 lô, ghi ra out_file."""
    qs = [{k: v for k, v in q.items()} for q in batch]
    generate_response(model_name=a.model, prompt=COT_PROMPT, queries=qs, output_path=str(out_file), n=1,
                      temperature=TEMPERATURE)
    return json.load(open(out_file, encoding="utf-8"))


def chunk_file(ci):
    return out_dir / "chunks" / f"chunk_{ci:04d}.json"


chunks = [data[i: i + a.chunk] for i in range(0, len(data), a.chunk)]
done = sum(chunk_file(ci).exists() for ci in range(len(chunks)))
log(f"== {data_path.name}: {len(data)} mẫu, {len(chunks)} lô x {a.chunk}; đã xong {done} lô")

# ---- Xử lý lỗi CUDA (OOM...): engine hỏng -> ghi lại rồi THOÁT để run_e0.sh khởi động lại với engine mới.
# Mỗi lần lô đó làm sập, lần sau chạy lô đó theo nhóm nhỏ hơn (50 -> 25 -> 12 -> ... -> 1) để giảm tải VRAM;
# một mẫu chạy riêng mà vẫn làm sập 2 lần thì ghi run_error và bỏ qua.
CRASH = out_dir / "crash_state.json"


def load_crash():
    return json.load(open(CRASH)) if CRASH.exists() else {}


def save_crash(st):
    json.dump(st, open(CRASH, "w"), indent=1)


def is_input_error(e):  # lỗi kiểm tra đầu vào (prompt quá dài...) -> engine vẫn khỏe
    return isinstance(e, ValueError)


def fatal(e, group):
    st = load_crash()
    key = str(group[0]["_idx"] // a.chunk)
    st[key] = st.get(key, 0) + 1
    if len(group) == 1:
        bad = st.setdefault("bad_single", {})
        bad[str(group[0]["_idx"])] = bad.get(str(group[0]["_idx"]), 0) + 1
    save_crash(st)
    log(f"LỖI ENGINE ({type(e).__name__}: {str(e)[:200]}) ở nhóm {group[0]['_idx']}..{group[-1]['_idx']}"
        f" — lô {key} đã sập {st[key]} lần -> thoát để khởi động lại")
    LOG.flush()
    os._exit(3)


t_all = time.time()
for ci, batch in enumerate(chunks):
    f = chunk_file(ci)
    if f.exists():
        continue
    t0 = time.time()
    tmp = f.with_suffix(".tmp.json")
    crashes = load_crash().get(str(ci), 0)
    if crashes:
        sub = max(1, a.chunk >> crashes)
        bad_single = load_crash().get("bad_single", {})
        # (29/11) Lưu kết quả TỪNG MẪU của lô đang chạy lại vào done_items/: engine sập lần nữa thì lần sau không
        # phải chạy lại các mẫu đã xong (trước đây mất cả lô: lô 11 phải chạy lại 550..593 từng mẫu, ~3 giờ mỗi lần).
        # Mẫu đã làm sập khi chạy riêng (bad_single ≥ 1) bị tách ra chạy riêng ở CUỐI lô; khi lô có mẫu như vậy thì
        # lỗi đã khoanh vùng được, các mẫu còn lại chạy theo nhóm ≥ 12 thay vì từng mẫu. Quy tắc bỏ qua giữ nguyên:
        # mẫu sập 2 lần khi chạy riêng -> run_error.
        idxs = {str(q["_idx"]) for q in batch}
        suspects = [q for q in batch if bad_single.get(str(q["_idx"]), 0) >= 1]
        if suspects:
            sub = max(sub, a.chunk >> min(crashes, 2))
        log(f"Lô {ci} đã làm sập engine {crashes} lần -> chạy theo nhóm {sub} mẫu"
            + (f", tách riêng mẫu nghi lỗi {[q['_idx'] for q in suspects]}" if suspects else ""))
        done_dir = out_dir / "done_items"
        done_dir.mkdir(exist_ok=True)
        res = []
        for q in batch:
            p = done_dir / f"{q['_idx']}.json"
            if p.exists():
                res.append(json.load(open(p, encoding="utf-8")))
        cached = {str(q["_idx"]) for q in res} & idxs
        if cached:
            log(f"  dùng lại {len(cached)} mẫu đã xong từ done_items/")
        rest = [q for q in batch if str(q["_idx"]) not in cached and q not in suspects]
        todo = [rest[i: i + sub] for i in range(0, len(rest), sub)]
        todo += [[q] for q in suspects if str(q["_idx"]) not in cached]
        for gi, group in enumerate(todo):
            if len(group) == 1 and bad_single.get(str(group[0]["_idx"]), 0) >= 2:
                b = dict(group[0]); b["response"] = None; b["run_error"] = "CUDA error lặp lại khi chạy riêng mẫu này (bỏ qua)"
                res.append(b); log(f"  mẫu {group[0]['_idx']} bỏ qua (sập 2 lần khi chạy riêng)"); continue
            part = f.with_suffix(f".g{gi}.json")
            try:
                out = run_batch(group, part)
                for item in out:
                    json.dump(item, open(done_dir / f"{item['_idx']}.json", "w", encoding="utf-8"), ensure_ascii=False)
                res += out
            except Exception as e:  # noqa: BLE001
                if not is_input_error(e):
                    fatal(e, group)
                if len(group) == 1:
                    b = dict(group[0]); b["response"] = None; b["run_error"] = f"{type(e).__name__}: {str(e)[:500]}"
                    res.append(b); log(f"  mẫu {group[0]['_idx']} lỗi: {b['run_error'][:200]}")
                else:
                    for q in group:  # lỗi đầu vào trong nhóm nhỏ -> chạy từng mẫu
                        one = f.with_suffix(f".one{q['_idx']}.json")
                        try:
                            res += run_batch([q], one)
                        except Exception as e2:  # noqa: BLE001
                            if not is_input_error(e2):
                                fatal(e2, [q])
                            b = dict(q); b["response"] = None; b["run_error"] = f"{type(e2).__name__}: {str(e2)[:500]}"
                            res.append(b)
                        finally:
                            one.unlink(missing_ok=True)
            finally:
                part.unlink(missing_ok=True)
        status = f"sub{sub}"
        json.dump(res, open(f, "w", encoding="utf-8"), indent=2, ensure_ascii=False)
        dt = time.time() - t0
        log(f"Lô {ci + 1}/{len(chunks)} xong ({status}) trong {dt:.0f}s = {dt / len(batch):.1f}s/mẫu")
        continue
    try:
        res = run_batch(batch, tmp)
        status = "ok"
    except Exception as e:  # noqa: BLE001
        if not is_input_error(e):
            fatal(e, batch)
        # Chia đôi lô thay vì chạy từng mẫu: lỗi kiểm tra đầu vào của vLLM (prompt quá dài...) xảy ra ngay khi thêm request,
        # nên các nửa lỗi tốn vài giây, còn các nửa tốt vẫn chạy theo lô (chạy từng mẫu với offload chậm ~200 s/mẫu).
        log(f"Lô {ci} lỗi cả lô: {type(e).__name__}: {str(e)[:300]} -> chia đôi")

        def run_split(group):
            if len(group) == 1:
                q = group[0]
                one = f.with_suffix(f".one{q['_idx']}.json")
                try:
                    return run_batch([q], one)
                except Exception as e2:  # noqa: BLE001
                    if not is_input_error(e2):
                        fatal(e2, [q])
                    bad = dict(q); bad["response"] = None; bad["run_error"] = f"{type(e2).__name__}: {str(e2)[:500]}"
                    log(f"  mẫu {q['_idx']} lỗi: {bad['run_error'][:200]}")
                    return [bad]
                finally:
                    one.unlink(missing_ok=True)
            part = f.with_suffix(f".part{group[0]['_idx']}_{len(group)}.json")
            try:
                return run_batch(group, part)
            except Exception as e3:  # noqa: BLE001
                if not is_input_error(e3):
                    fatal(e3, group)
                log(f"  nhóm {group[0]['_idx']}..{group[-1]['_idx']} lỗi ({type(e3).__name__}) -> chia đôi")
                h = len(group) // 2
                return run_split(group[:h]) + run_split(group[h:])
            finally:
                part.unlink(missing_ok=True)

        h = len(batch) // 2
        res = run_split(batch[:h]) + run_split(batch[h:])
        status = "split"
    json.dump(res, open(f, "w", encoding="utf-8"), indent=2, ensure_ascii=False)
    tmp.unlink(missing_ok=True)
    dt = time.time() - t0
    n_done = sum(chunk_file(c).exists() for c in range(len(chunks)))
    log(f"Lô {ci + 1}/{len(chunks)} xong ({status}) trong {dt:.0f}s = {dt / len(batch):.1f}s/mẫu | tổng {n_done}/{len(chunks)} lô")

# ---------------- Chạy lại các mẫu từng lỗi "prompt quá dài" (khi max_model_len đã được nâng) ----------------
for ci in range(len(chunks)):
    f = chunk_file(ci)
    items = json.load(open(f, encoding="utf-8"))
    redo = [q for q in items if q.get("run_error") and "maximum model length" in q["run_error"]
            and f"of {a.max_model_len}." not in q["run_error"]]  # chỉ chạy lại nếu lỗi xảy ra với max_model_len khác hiện tại
    if not redo:
        continue
    log(f"Lô {ci}: chạy lại {len(redo)} mẫu lỗi prompt quá dài với max_model_len={a.max_model_len}")
    for q in redo:
        q2 = {k: v for k, v in q.items() if k not in ("response", "run_error")}
        one = f.with_suffix(f".redo{q['_idx']}.json")
        try:
            new = run_batch([q2], one)[0]
        except Exception as e:  # noqa: BLE001
            if not is_input_error(e):
                fatal(e, [q2])
            new = dict(q2); new["response"] = None; new["run_error"] = f"{type(e).__name__}: {str(e)[:500]}"
        finally:
            one.unlink(missing_ok=True)
        new["redo_max_model_len"] = a.max_model_len
        items[[i for i, x in enumerate(items) if x["_idx"] == q["_idx"]][0]] = new
        log(f"  mẫu {q['_idx']}: {'OK' if new.get('response') else new['run_error'][:150]}")
        json.dump(items, open(f, "w", encoding="utf-8"), indent=2, ensure_ascii=False)

# ---------------- Ghép kết quả ----------------
allres = []
for ci in range(len(chunks)):
    allres += json.load(open(chunk_file(ci), encoding="utf-8"))
allres.sort(key=lambda q: q["_idx"])
final = out_dir / f"{a.model.split('/')[-1]}.json"
json.dump(allres, open(final, "w", encoding="utf-8"), indent=2, ensure_ascii=False)

import transformers, torch  # noqa: E402
meta = {
    "data": str(data_path), "n": len(allres), "model": a.model, "chunk": a.chunk,
    "n_run_error": sum(1 for q in allres if q.get("run_error")),
    "elapsed_sec_this_process": round(time.time() - t_all, 1), "model_load_sec": _CACHED.get("load_sec"),
    "generation": {"temperature": TEMPERATURE, "max_tokens": 10240, "prompt": "COT_PROMPT gốc của SciVer",
                   "seed": "không đặt (mặc định vLLM)",
                   "retrieved_blocks": a.blocks or None},
    "env": {"vllm": vllm.__version__, "torch": torch.__version__, "cuda": torch.version.cuda,
            "transformers": transformers.__version__, "python": sys.version.split()[0]},
    "deviations_vs_paper": [
        "vLLM 0.10.2 + torch 2.8.0+cu128 + transformers 4.56.1 (paper: vLLM 0.9.0.1) — bản cũ không có kernel cho RTX 5070 Ti (sm_120)",
        f"cpu_offload_gb={a.cpu_offload_gb}, max_model_len={a.max_model_len}, gpu_memory_utilization={a.gpu_mem}, max_num_seqs={a.max_num_seqs} — GPU 16 GB",
        "Ép bật pinned memory trong WSL (vLLM tự tắt) — cần cho cpu-offload V1",
        "Phần mã hóa ảnh (ViT) dùng torch SDPA thay xFormers (xFormers gọi kernel FA3 của Hopper, lỗi trên sm_120)",
        f"Chạy theo lô {a.chunk} mẫu (paper: 1 lần cho cả file); không ảnh hưởng prompt/tham số sinh",
        "Lô làm engine lỗi CUDA (OOM do ảnh lớn) được chạy lại sau khi khởi động lại engine, theo nhóm nhỏ hơn; xem crash_state.json",
        "val: lô 0–11 chạy với max_model_len=32768, các lô sau 45056 (paper: mặc định 128000); mẫu lỗi 'prompt quá dài' được chạy lại với giá trị mới (trường redo_max_model_len)"
        if not (a.blocks or a.temperature is not None) else f"max_model_len={a.max_model_len} cho toàn bộ lượt chạy",
    ] + ([f"temperature={TEMPERATURE} (paper: 1.0) — khuôn Table 4 của nhóm chạy tất định"] if a.temperature is not None else [])
      + ([f"Nối khối bằng chứng tìm thêm ({a.blocks}) vào cuối phần Context của prompt gốc; template không đổi"] if a.blocks else []),
    "sciver_commit": subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip(),
    "date_finished": datetime.now().isoformat(timespec="seconds"),
}
json.dump(meta, open(out_dir / "run_meta.json", "w", encoding="utf-8"), indent=2, ensure_ascii=False)
log(f"== XONG {data_path.name}: {len(allres)} mẫu, lỗi chạy {meta['n_run_error']} -> {final}")
