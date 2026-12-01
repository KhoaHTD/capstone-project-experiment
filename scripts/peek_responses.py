"""Xem phần cuối các câu trả lời: python scripts/peek_responses.py <file.json> [số ký tự cuối=300] [số mẫu=10]"""
import json, sys
d = json.load(open(sys.argv[1], encoding="utf-8"))
tail = int(sys.argv[2]) if len(sys.argv) > 2 else 300
n = int(sys.argv[3]) if len(sys.argv) > 3 else 10
for q in d[:n]:
    r = q.get("response") or ""
    print(f"label={q['label']} | type={q['claim_type']} | len={len(r)} | run_error={q.get('run_error')}")
    print(repr(r[-tail:]))
    print("---")
