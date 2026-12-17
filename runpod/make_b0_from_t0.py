"""Biến kết quả baseline t0 (code SciVer gốc, A40, T=0, 1.000 claim val) thành file B0 cho pipeline sciver_pilot.

Vì sao: chạy lại B0 bằng scripts/b0_run_sciver.py gọi generate_response MỘT lần cho cả 1.000 claim,
đúng kiểu đã làm Pod A40 (50 GB RAM) bị hệ thống giết (oom_kill, 15–16/12/2026). Lượt t0 ở
/workspace/results/t0 đã chạy cùng môi trường (vLLM 0.9.0.1, torch 2.7.0, transformers 4.51.3),
cùng model @ cc594898, T=0, prompt CoT gốc, max_tokens 10240, chỉ khác là chạy theo lô 50 claim.

Script chỉ THÊM hai khóa vào mỗi dòng, không đổi câu trả lời:
  claim_id = "validation-<vị trí>"   (x1_parity_cmp.py và b0-import đọc khóa này)
  _idx     = <vị trí>                 (b0-import cũng đọc được)
Trước khi ghi, kiểm từng dòng khớp valset.json theo đúng thứ tự (claim và request_id).

    python /workspace/make_b0_from_t0.py \
        --t0 /workspace/results/t0/responses/Qwen2.5-VL-7B-Instruct.json \
        --valset data/raw/SciVer/valset.json \
        --out outputs/b0_cloud/full_t0_run1/Qwen2.5-VL-7B-Instruct.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
from datetime import datetime
from pathlib import Path


def sha256(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--t0", required=True)
    ap.add_argument("--valset", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--split", default="validation")
    a = ap.parse_args(argv)

    t0, val, out = Path(a.t0), Path(a.valset), Path(a.out)
    if out.exists():
        print(f"LỖI: đã có {out}. Không ghi đè; xóa tay nếu thật sự muốn làm lại.", file=sys.stderr)
        return 2
    rows = json.loads(t0.read_text(encoding="utf-8"))
    ref = json.loads(val.read_text(encoding="utf-8"))
    if len(rows) != len(ref):
        print(f"LỖI: t0 có {len(rows)} dòng, valset có {len(ref)}", file=sys.stderr)
        return 3
    bad = [i for i, (r, q) in enumerate(zip(rows, ref))
           if r.get("claim") != q.get("claim") or r.get("request_id") != q.get("request_id")]
    if bad:
        print(f"LỖI: {len(bad)} dòng không khớp valset theo thứ tự, vd vị trí {bad[:5]}", file=sys.stderr)
        return 3
    no_resp = [i for i, r in enumerate(rows) if not isinstance(r.get("response"), str)]
    if no_resp:
        print(f"LỖI: {len(no_resp)} dòng không có câu trả lời, vd {no_resp[:5]}", file=sys.stderr)
        return 3

    for i, r in enumerate(rows):
        r["claim_id"] = f"{a.split}-{i}"
        r["_idx"] = i
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(rows, ensure_ascii=False, indent=4), encoding="utf-8")

    meta_src = t0.parent.parent / "run_meta.json"
    meta = {"made_by": "runpod/make_b0_from_t0.py", "date": datetime.now().isoformat(timespec="seconds"),
            "source": str(t0.resolve()), "source_sha256": sha256(t0), "valset_sha256": sha256(val),
            "n": len(rows), "change": "chỉ thêm claim_id và _idx; câu trả lời giữ nguyên",
            "note": "B0 = lượt t0 baseline (run_baseline.sh RUN=t0, theo lô 50 claim), không chạy lại trên Pod này"}
    if meta_src.exists():
        meta["source_run_meta"] = json.loads(meta_src.read_text(encoding="utf-8"))
        shutil.copy(meta_src, out.parent / "run_meta_t0_goc.json")
    (out.parent / "run_meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"xong: {len(rows)} claim, khớp valset theo thứ tự -> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
