"""python src/score.py <file kết quả .json>   — chấm theo cách gốc (acc_evaluation.py) và cách chặt.

Cách chặt chính thức từ 18/11/2026 là strict_v2 (src/scoring.py: gộp v1 của nhóm với pred_new của sciverx,
thiết kế chỉ trên valset). Vẫn in v1 để đối chiếu với E0_REPORT bản đầu.
"""
import collections
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from scoring import correct, orig_pred, strict_v1, strict_v2  # noqa: E402

items = json.load(open(sys.argv[1], encoding="utf-8"))
cnt, acc = collections.Counter(), collections.defaultdict(collections.Counter)
unparsed = collections.Counter()
for it in items:
    r = it.get("response")
    preds = {"gốc": orig_pred(r), "chặt v1": strict_v1(r), "chặt v2": strict_v2(r)}
    for key in (it["claim_type"], "total"):
        cnt[key] += 1
        for name, p in preds.items():
            acc[name][key] += correct(p, it["label"])
    for name in ("chặt v1", "chặt v2"):
        unparsed[name] += preds[name] is None
names = ["gốc", "chặt v1", "chặt v2"]
print(f"{'loại':<12}{'n':>5}" + "".join(f"{n:>10}" for n in names))
for k in ["direct", "parallel", "sequential", "analytical", "total"]:
    if cnt[k]:
        print(f"{k:<12}{cnt[k]:>5}" + "".join(f"{100 * acc[n][k] / cnt[k]:>10.1f}" for n in names))
print("Không đọc được kết luận: " + ", ".join(f"{n} {unparsed[n]}/{len(items)}" for n in ("chặt v1", "chặt v2")))
