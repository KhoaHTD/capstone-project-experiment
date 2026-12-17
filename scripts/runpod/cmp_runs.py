"""So nhiều lần chạy trên A40 với t0. python cmp_runs.py <scoring_dir> <valset> <outputs_dir> t0 t1 t1_s1 [t1_s2]"""
import json
import sys
from itertools import combinations
from math import comb
from pathlib import Path

sys.path.insert(0, sys.argv[1])
from scoring import orig_pred, strict_v2, correct  # noqa: E402

val = json.load(open(sys.argv[2], encoding="utf-8"))
O = Path(sys.argv[3])
names = sys.argv[4:]
runs = {}
for n in names:
    d = json.load(open(O / f"runpod_a40_{n}" / "responses" / "Qwen2.5-VL-7B-Instruct.json", encoding="utf-8"))
    assert len(d) == 1000 and all(a["claim"] == b["claim"] for a, b in zip(d, val)), n
    runs[n] = [(strict_v2(x.get("response") or ""), int(correct(orig_pred(x.get("response") or ""), v["label"])),
                int(correct(strict_v2(x.get("response") or ""), v["label"])), bool(orig_pred(x.get("response") or "")))
               for x, v in zip(d, val)]
lab = [v["label"] is True for v in val]
types = [v["claim_type"] for v in val]


def mcn(b, c):
    n, k = b + c, min(b, c)
    return min(1.0, 2 * sum(comb(n, i) for i in range(k + 1)) / 2 ** n) if n else 1.0


print("Lần | gốc | chặt | đoán yes | Entailed | Refuted | không đọc được KL")
for n, r in runs.items():
    e = sum(r[i][1] for i in range(1000) if lab[i]) / sum(lab) * 100
    f = sum(r[i][1] for i in range(1000) if not lab[i]) / (1000 - sum(lab)) * 100
    print(f"{n} | {sum(x[1] for x in r) / 10:.1f} | {sum(x[2] for x in r) / 10:.1f} | {sum(x[3] for x in r)} | "
          f"{e:.1f} | {f:.1f} | {sum(x[0] is None for x in r)}")
print("theo loại (gốc):")
for n, r in runs.items():
    print("  ", n, {t: round(sum(r[i][1] for i in range(1000) if types[i] == t) / types.count(t) * 100, 1)
                     for t in ("direct", "parallel", "sequential", "analytical")})

print("\nt0 so với từng lần t1 (McNemar):")
for n in names[1:]:
    for g, gname in ((1, "gốc"), (2, "chặt")):
        b = sum(runs["t0"][i][g] and not runs[n][i][g] for i in range(1000))
        c = sum(runs[n][i][g] and not runs["t0"][i][g] for i in range(1000))
        print(f"  t0 vs {n} [{gname}]: {b}/{c}, chênh {(b - c) / 10:+.1f}, p={mcn(b, c):.2g}")

print("\nTrùng kết luận (chặt) giữa các cặp:")
for a, b in combinations(names, 2):
    s = sum(runs[a][i][0] == runs[b][i][0] for i in range(1000))
    print(f"  {a} - {b}: {s / 10:.1f}%")

t1s = names[1:]
if len(t1s) >= 2:
    accs = [sum(x[1] for x in runs[n]) / 10 for n in t1s]
    print(f"\nT=1 trên A40 ({len(t1s)} lần), gốc: {accs}, trung bình {sum(accs) / len(accs):.1f}, "
          f"khoảng {min(accs):.1f}–{max(accs):.1f}")
    stable = sum(len({runs[n][i][0] for n in t1s}) == 1 for i in range(1000))
    print(f"  claim giữ nguyên kết luận ở cả {len(t1s)} lần T=1: {stable / 10:.1f}%")
if len(t1s) == 3:
    for g, gname in ((1, "gốc"), (2, "chặt")):
        maj = []
        for i in range(1000):
            votes = [runs[n][i][0] for n in t1s] if g == 2 else [("yes" if runs[n][i][3] else "no") for n in t1s]
            y, no = votes.count("yes"), votes.count("no")
            p = "yes" if y > no else ("no" if no > y else None)
            maj.append(int(correct(p, val[i]["label"])))
        b = sum(runs["t0"][i][g] and not maj[i] for i in range(1000))
        c = sum(maj[i] and not runs["t0"][i][g] for i in range(1000))
        print(f"  bỏ phiếu đa số 3 lần T=1 [{gname}]: {sum(maj) / 10:.1f}; t0 vs bỏ phiếu {b}/{c}, p={mcn(b, c):.2g}")
