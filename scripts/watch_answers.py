"""Xem câu trả lời của mô hình ngay khi mỗi lô (50 claim) xong — chỉ đọc file, không ảnh hưởng lần chạy.

wsl -d Ubuntu-22.04 -- ~/miniconda3/bin/python /mnt/d/FPTU/Capstone/test/scripts/watch_answers.py [test|val] [số mẫu mỗi lô=3]
Thoát: Ctrl+C
"""
import glob, json, os, random, sys, time, textwrap

SPLIT = sys.argv[1] if len(sys.argv) > 1 else "test"
N = int(sys.argv[2]) if len(sys.argv) > 2 else 3
DIR = os.path.expanduser(f"~/capstone-sciver/outputs/e0_qwen7b/{SPLIT}/chunks")
C = dict(r="\033[31m", g="\033[32m", y="\033[33m", b="\033[36m", m="\033[35m", d="\033[2m", B="\033[1m", x="\033[0m")


def last_answer(r):
    import re
    m = re.findall(r"(?:final\s+answer\s+is|answer)\s*\**\s*:?\s*\**\s*(?:answer\s*:\s*\**\s*)?(yes|no)\b", r or "", re.I)
    return m[-1].lower() if m else None


def show(path):
    d = json.load(open(path, encoding="utf-8"))
    ok = sum((last_answer(q.get("response")) == "yes") == (q["label"] is True) for q in d)
    print(f"\n{C['B']}{C['m']}══════ {os.path.basename(path)} — {len(d)} claim, đúng (chấm chặt) {ok}/{len(d)} ══════{C['x']}")
    for q in random.sample(d, min(N, len(d))):
        pred = last_answer(q.get("response"))
        right = pred is not None and (pred == "yes") == (q["label"] is True)
        print(f"\n{C['B']}[{q['claim_type']}]{C['x']} {C['b']}CLAIM:{C['x']} {q['claim']}")
        print(f"{C['d']}Nhãn đúng: {'Entailed (yes)' if q['label'] else 'Refuted (no)'}{C['x']}")
        print(f"{C['y']}--- Mô hình suy luận ---{C['x']}")
        for line in (q.get("response") or "(không có câu trả lời)").splitlines():
            print(textwrap.fill(line, 110) if line.strip() else "")
        tag = f"{C['g']}✔ ĐÚNG" if right else f"{C['r']}✘ SAI"
        print(f"{C['B']}{tag}{C['x']} (mô hình kết luận: {pred})")
        print(C['d'] + "─" * 110 + C['x'])


seen = set()
files = sorted(glob.glob(f"{DIR}/chunk_*.json"))
if files:  # hiện lô mới nhất trước
    show(files[-1])
seen.update(files)
print(f"\n{C['d']}Đang chờ lô tiếp theo xong... (mỗi lô ~30–60 phút, Ctrl+C để thoát){C['x']}")
while True:
    time.sleep(20)
    for f in sorted(glob.glob(f"{DIR}/chunk_*.json")):
        if f not in seen:
            seen.add(f)
            time.sleep(2)  # chờ ghi file xong
            show(f)
            print(f"\n{C['d']}Đang chờ lô tiếp theo xong...{C['x']}")
