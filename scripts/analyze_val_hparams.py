"""Phân tích tác động các tham số/thiết kế của SciVer lên kết quả E0 — CHỈ dùng VALSET (quy ước nhóm).

python scripts/analyze_val_hparams.py   (chạy trong ~/capstone-sciver, env sciver-vllm)
"""
import collections, json, os, re, statistics, sys
from pathlib import Path

sys.path.insert(0, "src")
from sciver_compat import resolve, prepare_context  # noqa: E402
from PIL import Image  # noqa: E402

OUT = "outputs/e0_qwen7b/val/Qwen2.5-VL-7B-Instruct.json"
OLD = "outputs/e0_qwen7b/val_old_maxlen16k/chunk_0000.json"
d = json.load(open(OUT, encoding="utf-8"))
PAT = re.compile(r"(?:final\s+answer\s+is|answer)\s*\**\s*:?\s*\**\s*(?:answer\s*:\s*\**\s*)?(yes|no)\b", re.I)


def strict(r):
    m = PAT.findall(r or "")
    return m[-1].lower() if m else None


def orig_yes(r):
    return "yes" in (r or "").lower()


def acc(items, f):
    return 100 * sum(f(q) for q in items) / max(1, len(items))


ok_s = lambda q: strict(q["response"]) is not None and (strict(q["response"]) == "yes") == (q["label"] is True)  # noqa: E731
ok_o = lambda q: orig_yes(q["response"]) == (q["label"] is True)  # noqa: E731

print("=" * 70, "\n1) PHÂN BỐ NHÃN & XU HƯỚNG TRẢ LỜI (chấm chặt)")
for t in ["direct", "parallel", "sequential", "analytical", "TỔNG"]:
    it = d if t == "TỔNG" else [q for q in d if q["claim_type"] == t]
    pos = sum(q["label"] is True for q in it)
    py = sum(strict(q["response"]) == "yes" for q in it)
    pn = sum(strict(q["response"]) == "no" for q in it)
    tp = sum(strict(q["response"]) == "yes" and q["label"] is True for q in it)
    tn = sum(strict(q["response"]) == "no" and q["label"] is False for q in it)
    print(f"{t:<11} n={len(it):4} | nhãn yes {100*pos/len(it):5.1f}% | mô hình nói yes {100*py/len(it):5.1f}% no {100*pn/len(it):5.1f}% "
          f"| recall(Entailed) {100*tp/max(1,pos):5.1f}% recall(Refuted) {100*tn/max(1,len(it)-pos):5.1f}%")

print("=" * 70, "\n2) CÁCH CHẤM GỐC ('yes' ở bất kỳ đâu) — các ca chấm gốc khác chấm chặt")
diff = [q for q in d if orig_yes(q["response"]) != (strict(q["response"]) == "yes")]
print(f"Số mẫu mà 'có chữ yes' ≠ 'kết luận yes': {len(diff)}/{len(d)}")
why = collections.Counter()
for q in diff:
    r = (q["response"] or "").lower()
    words = set(re.findall(r"\w*yes\w*", r))
    if strict(q["response"]) is None:
        why["không có kết luận (bị tính theo chữ 'yes')"] += 1
    elif words - {"yes"}:
        why["chữ chứa 'yes' trong từ khác: " + ",".join(sorted(words - {"yes"}))] += 1
    else:
        why["kết luận 'no' nhưng có chữ 'yes' trong lập luận"] += 1
for k, v in why.most_common(12):
    print(f"  {v:4}  {k}")
flip_up = sum(ok_o(q) and not ok_s(q) for q in d)
flip_dn = sum(ok_s(q) and not ok_o(q) for q in d)
print(f"Chấm gốc tính ĐÚNG mà chấm chặt tính sai: {flip_up} | ngược lại: {flip_dn}")
bayes = [q for q in d if re.search(r"bayes|eyes|yesterday", (q["response"] or "").lower())]
print(f"Câu trả lời có 'bayes/eyes/yesterday' (substring 'yes' giả): {len(bayes)}")

print("=" * 70, "\n3) KHÔNG ĐỌC ĐƯỢC KẾT LUẬN (chấm chặt)")
unp = [q for q in d if strict(q["response"]) is None]
L = [len(q["response"] or "") for q in d]
print(f"{len(unp)} mẫu. Độ dài (ký tự) TB toàn bộ {statistics.mean(L):.0f}, trung vị {statistics.median(L):.0f}, max {max(L)}")
print(f"Độ dài nhóm không đọc được: TB {statistics.mean([len(q['response'] or '') for q in unp]):.0f}, max {max(len(q['response'] or '') for q in unp)}")
tails = collections.Counter()
for q in unp:
    t = (q["response"] or "")[-160:].replace("\n", " ")
    if re.search(r"\b(yes|no)\b", t, re.I):
        tails["có yes/no ở cuối nhưng sai định dạng"] += 1
    elif len(q["response"] or "") > 20000:
        tails["rất dài (có thể lặp vô hạn / hết token)"] += 1
    else:
        tails["kết thúc không có yes/no"] += 1
for k, v in tails.items():
    print(f"  {v:4}  {k}")
for q in unp[:3]:
    print("   ví dụ đuôi:", repr((q["response"] or "")[-200:]))
long_rep = [q for q in d if len(q["response"] or "") > 15000]
print(f"Câu trả lời > 15k ký tự (dấu hiệu lặp do temperature 1.0): {len(long_rep)}")

print("=" * 70, "\n4) ĐỘ NGẪU NHIÊN (temperature 1.0, seed không dùng): 2 lần chạy cùng 50 mẫu val lô 0")
if os.path.exists(OLD):
    old = {q["_idx"]: q for q in json.load(open(OLD, encoding="utf-8"))}
    pairs = [(old[q["_idx"]], q) for q in d if q["_idx"] in old and old[q["_idx"]].get("response")]
    same = sum(strict(a["response"]) == strict(b["response"]) for a, b in pairs)
    acc_a = 100 * sum(ok_s(a) for a, _ in pairs) / len(pairs)
    acc_b = 100 * sum(ok_s(b) for _, b in pairs) / len(pairs)
    print(f"{len(pairs)} cặp: kết luận giống nhau {same}/{len(pairs)} ({100*same/len(pairs):.0f}%). "
          f"Acc lần 1 {acc_a:.1f}% vs lần 2 {acc_b:.1f}% (chấm chặt)")

print("=" * 70, "\n5) ĐỘ DÀI NGỮ CẢNH & KÍCH THƯỚC ẢNH vs ACCURACY (chấm chặt)")
rows = []
for q in d:
    ctx = len(prepare_context(resolve(q["paper_path"]), q["section"]))
    paths = [q["image_path"]] if "image_path" in q else [q["item1_path"], q["item2_path"]]
    px = 0
    for p in paths:
        w, h = Image.open(resolve(p)).size
        if min(w, h) < 224:
            s = 224 / min(w, h); w, h = int(w * s), int(h * s)
        px += w * h
    rows.append((ctx, px / 784, ok_s(q), q["claim_type"]))  # 784 = 28*28 px ~ 1 token ảnh sau gộp 2x2 patch 14px


def quart(idx, name, unit):
    s = sorted(rows, key=lambda r: r[idx])
    k = len(s) // 4
    print(f"{name}:")
    for i in range(4):
        part = s[i * k:(i + 1) * k] if i < 3 else s[3 * k:]
        print(f"  Q{i+1}: {part[0][idx]:>9.0f}–{part[-1][idx]:>9.0f} {unit} | acc {100*sum(r[2] for r in part)/len(part):5.1f}% (n={len(part)})")


quart(0, "Độ dài ngữ cảnh văn bản", "ký tự")
quart(1, "Token ảnh ước tính (tổng các ảnh, vLLM không giới hạn max_pixels)", "tok")
big = [r for r in rows if r[1] > 1280 * len([1])]
print(f"Mẫu có tổng token ảnh > 1280 (mức max_pixels mà code SciVer định đặt): {sum(r[1] > 1280 for r in rows)}; > 2560: {sum(r[1] > 2560 for r in rows)}")
