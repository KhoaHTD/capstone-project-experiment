"""python src/export_per_claim.py <file kết quả .json> <file .csv>

Xuất kết quả từng claim ra CSV (UTF-8 có BOM để mở bằng Excel), chấm bằng src/scoring.py:
- pred_orig: 'yes'/'no' theo acc_evaluation.py ('yes' ở bất kỳ đâu); rỗng nếu câu trả lời rỗng (tính sai).
- pred_v2: kết luận cuối theo strict_v2; rỗng nếu không đọc được (tính sai).
- evidence_types: loại bằng chứng chuẩn ('table', 'chart', 'chart+table'); table_only = chỉ có bảng.
- idx: vị trí claim trong file dữ liệu gốc (valset.json/testset.json, đếm từ 0); cùng idx = cùng claim
  giữa các lần chạy. paperid + request_id là khóa gốc của SciVer.
"""
import csv
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from scoring import correct, orig_pred, strict_v2  # noqa: E402

COLS = ["idx", "paperid", "request_id", "claim_type", "evidence_types", "table_only", "label", "claim",
        "response", "pred_orig", "correct_orig", "pred_v2", "correct_v2", "run_error", "response_chars", "nul_removed"]


def evidence_types(it):
    if it["claim_type"] in ("direct", "analytical"):
        types = {it["type"]}
    else:
        types = {it["item1_type"], it["item2_type"]}
    return "+".join(sorted(types))


def main(src, dst):
    items = json.load(open(src, encoding="utf-8"))
    items = sorted(items, key=lambda x: int(x["_idx"]))
    Path(dst).parent.mkdir(parents=True, exist_ok=True)
    with open(dst, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=COLS)
        w.writeheader()
        for it in items:
            r = it.get("response") or ""
            po, pv = orig_pred(r), strict_v2(r)  # chấm trên câu trả lời nguyên bản
            # CSV không chứa được ký tự NUL (claim val idx 101 của SciVer có \x00) → bỏ khi ghi, đếm ở nul_removed
            claim = it["claim"]
            nul = r.count("\x00") + claim.count("\x00")
            r, claim = r.replace("\x00", ""), claim.replace("\x00", "")
            ev = evidence_types(it)
            w.writerow({
                "idx": int(it["_idx"]), "paperid": it["paperid"], "request_id": it["request_id"],
                "claim_type": it["claim_type"], "evidence_types": ev, "table_only": int(ev == "table"),
                "label": int(it["label"] is True), "claim": claim, "response": r,
                "pred_orig": "" if po is None else ("yes" if po else "no"),
                "correct_orig": int(correct(po, it["label"])),
                "pred_v2": pv or "", "correct_v2": int(correct(pv, it["label"])),
                "run_error": it.get("run_error", ""), "response_chars": len(it.get("response") or ""), "nul_removed": nul,
            })
    print(f"{dst}: {len(items)} dòng")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
