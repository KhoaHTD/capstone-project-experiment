"""Ghép lô t1 (A40) rồi so t0/t1 trên A40 và với máy nhà, từng claim.
python cmp_t0_t1.py <scoring_dir> <valset> <a40_t0_json> <a40_t1_dir> <home_t0_csv> <home_t1_csv>"""
import csv
import glob
import json
import sys
from collections import defaultdict
from math import comb
from pathlib import Path

sys.path.insert(0, sys.argv[1])
from scoring import orig_pred, strict_v2, correct  # noqa: E402

val = json.load(open(sys.argv[2], encoding="utf-8"))
t0 = json.load(open(sys.argv[3], encoding="utf-8"))
t1_dir = Path(sys.argv[4])
t1 = []
for f in sorted(glob.glob(str(t1_dir / "chunks" / "chunk_*.json"))):
    t1 += json.load(open(f, encoding="utf-8"))
assert len(t1) == len(t0) == len(val) == 1000
assert all(a["claim"] == b["claim"] == c["claim"] for a, b, c in zip(t1, t0, val))
out = t1_dir / "responses" / "Qwen2.5-VL-7B-Instruct.json"
if not out.exists():
    out.parent.mkdir(parents=True, exist_ok=True)
    json.dump(t1, open(out, "w", encoding="utf-8"), indent=4, ensure_ascii=False)
    print("đã ghép", out)


def csv_rows(p):
    return {int(r["idx"]): r for r in csv.DictReader(open(p, encoding="utf-8-sig"))}


h0, h1 = csv_rows(sys.argv[5]), csv_rows(sys.argv[6])


def mcn(b, c):
    n, k = b + c, min(b, c)
    return min(1.0, 2 * sum(comb(n, i) for i in range(k + 1)) / 2 ** n) if n else 1.0


R = {"A40_t0": [], "A40_t1": [], "nha_t0": [], "nha_t1": []}  # (pred_v2, correct_o, correct_v)
types = [x["claim_type"] for x in val]
for i, x in enumerate(val):
    for name, it in (("A40_t0", t0[i]), ("A40_t1", t1[i])):
        r = it.get("response") or ""
        po, pv = orig_pred(r), strict_v2(r)
        R[name].append((pv, int(correct(po, x["label"])), int(correct(pv, x["label"]))))
    for name, h in (("nha_t0", h0[i]), ("nha_t1", h1[i])):
        R[name].append((h["pred_v2"] or None, int(h["correct_orig"]), int(h["correct_v2"])))

print("\nAccuracy (gốc / chặt v2):")
for k, v in R.items():
    print(f"  {k}: {sum(x[1] for x in v) / 10:.1f} / {sum(x[2] for x in v) / 10:.1f}")
print("  A40_t1 theo loại (gốc):", {t: f"{sum(R['A40_t1'][i][1] for i in range(1000) if types[i] == t) / types.count(t) * 100:.1f}" for t in sorted(set(types))})


def pair(a, b, label):
    for g, name in ((1, "gốc"), (2, "chặt")):
        bb = sum(R[a][i][g] and not R[b][i][g] for i in range(1000))
        cc = sum(R[b][i][g] and not R[a][i][g] for i in range(1000))
        print(f"  [{name}] chỉ {a} đúng {bb}, chỉ {b} đúng {cc}, chênh {(bb - cc) / 10:+.1f} điểm, McNemar p={mcn(bb, cc):.2g}")
    same = sum(R[a][i][0] == R[b][i][0] for i in range(1000))
    by = defaultdict(lambda: [0, 0])
    for i in range(1000):
        by[types[i]][0] += R[a][i][0] == R[b][i][0]
        by[types[i]][1] += 1
    print(f"  trùng kết luận (chặt): {same}/1000 = {same / 10:.1f}% | " + ", ".join(f"{t} {v[0] / v[1] * 100:.0f}%" for t, v in sorted(by.items())))


for a, b, label in (("A40_t0", "A40_t1", "so sánh chính, cùng máy"),
                    ("A40_t1", "nha_t1", "T=1 hai máy"),
                    ("A40_t0", "nha_t0", "T=0 hai máy")):
    print(f"\n{a} so với {b} ({label}):")
    pair(a, b, label)
