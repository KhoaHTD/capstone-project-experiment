"""So t0 trên A40 với Original T=0 máy nhà, từng claim. python cmp_a40_home.py <scoring_dir> <a40_json> <home_t0_csv> <home_t1_csv>"""
import csv
import json
import sys
from collections import Counter, defaultdict
from math import comb

sys.path.insert(0, sys.argv[1])
from scoring import orig_pred, strict_v2, correct  # noqa: E402

a40 = json.load(open(sys.argv[2], encoding="utf-8"))


def load_csv(p):
    return {int(r["idx"]): r for r in csv.DictReader(open(p, encoding="utf-8-sig"))}


home, home_t1 = load_csv(sys.argv[3]), load_csv(sys.argv[4])
assert len(a40) == 1000 == len(home) == len(home_t1)


def mcnemar(b, c):
    n = b + c
    k = min(b, c)
    return min(1.0, 2 * sum(comb(n, i) for i in range(k + 1)) / 2 ** n) if n else 1.0


rows = []
mism = 0
for i, it in enumerate(a40):
    h = home[i]
    if it["claim"].replace("\x00", "") != h["claim"]:
        mism += 1
    r = it.get("response") or ""
    po, pv = orig_pred(r), strict_v2(r)
    rows.append({
        "type": it["claim_type"], "label": it["label"] is True,
        "a_o": int(correct(po, it["label"])), "a_v": int(correct(pv, it["label"])), "a_pv": pv,
        "h_o": int(h["correct_orig"]), "h_v": int(h["correct_v2"]), "h_pv": h["pred_v2"] or None,
        "t1_o": int(home_t1[i]["correct_orig"]), "t1_v": int(home_t1[i]["correct_v2"]),
        "len": len(r), "h_len": int(h["response_chars"]), "h_err": h["run_error"],
    })
print("claim lệch thứ tự/nội dung:", mism)

for g in ("o", "v"):
    name = "gốc" if g == "o" else "chặt v2"
    acc_a = sum(r[f"a_{g}"] for r in rows) / 10
    acc_h = sum(r[f"h_{g}"] for r in rows) / 10
    b = sum(r[f"a_{g}"] and not r[f"h_{g}"] for r in rows)
    c = sum(r[f"h_{g}"] and not r[f"a_{g}"] for r in rows)
    print(f"[{name}] A40 {acc_a:.1f} | nhà {acc_h:.1f} | chỉ A40 đúng {b}, chỉ nhà đúng {c}, McNemar p={mcnemar(b, c):.3f}")
    bt = sum(r[f"a_{g}"] and not r[f"t1_{g}"] for r in rows)
    ct = sum(r[f"t1_{g}"] and not r[f"a_{g}"] for r in rows)
    print(f"   so với E0 T=1 máy nhà ({sum(r[f't1_{g}'] for r in rows) / 10:.1f}): chỉ A40-t0 đúng {bt}, "
          f"chỉ T=1 đúng {ct}, p={mcnemar(bt, ct):.2g}")

same = sum(r["a_pv"] == r["h_pv"] for r in rows)
print(f"Kết luận (chặt v2) trùng nhau: {same}/1000 = {same / 10:.1f}%")
by = defaultdict(lambda: [0, 0])
for r in rows:
    by[r["type"]][0] += r["a_pv"] == r["h_pv"]
    by[r["type"]][1] += 1
print("  theo loại:", {k: f"{v[0]}/{v[1]}" for k, v in by.items()})
print("Không đọc được kết luận (chặt): A40", sum(r["a_pv"] is None for r in rows), "| nhà", sum(r["h_pv"] is None for r in rows))
print("Câu trả lời rất dài (>30k ký tự): A40", sum(r["len"] > 30000 for r in rows), "| nhà", sum(r["h_len"] > 30000 for r in rows))
print("Độ dài trung vị (ký tự): A40", sorted(r["len"] for r in rows)[500], "| nhà", sorted(r["h_len"] for r in rows)[500])
print("Nhà có run_error:", sum(bool(r["h_err"]) for r in rows))
print("Dự đoán yes (chặt): A40", sum(r["a_pv"] == "yes" for r in rows), "| nhà", sum(r["h_pv"] == "yes" for r in rows))
acc_lbl = Counter()
for r in rows:
    acc_lbl[("E" if r["label"] else "R", "a")] += r["a_o"]
    acc_lbl[("E" if r["label"] else "R", "h")] += r["h_o"]
nE = sum(r["label"] for r in rows)
print(f"Theo nhãn (gốc): Entailed A40 {acc_lbl[('E','a')]/nE*100:.1f} / nhà {acc_lbl[('E','h')]/nE*100:.1f}; "
      f"Refuted A40 {acc_lbl[('R','a')]/(1000-nE)*100:.1f} / nhà {acc_lbl[('R','h')]/(1000-nE)*100:.1f}")
