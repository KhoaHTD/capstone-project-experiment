"""Kiểm tra cấu trúc dataset SciVer. Chạy: python scripts/00_check_data.py
(Theo AGENT_SETUP.md, Giai đoạn 5; thêm kiểm tra khớp ID bằng chứng và các trường dễ rò đáp án.)"""
import collections, json, os, statistics
from pathlib import Path

ROOT = Path(os.environ.get("SCIVER_DATA", "data/SciVer")).resolve()
REQ_COMMON = ["claim", "claim_type", "label", "paper_path", "section"]
REQ_SINGLE = ["type", "item", "image_path"]
REQ_PAIR = ["item1", "item2", "item1_type", "item2_type", "item1_path", "item2_path"]
LEAK_FIELDS = ["origin_statement", "perturbed_statement", "perturbed_explanation"]


def resolve(p):
    if not p:
        return None
    q = Path(p)
    for cand in (q, ROOT / q, ROOT.parent / q, ROOT / "papers" / q.name, ROOT / "images" / q.name):
        if cand.is_file():
            return cand
    return None


def load(path):
    raw = json.load(open(path, encoding="utf-8"))
    return raw if isinstance(raw, list) else list(raw.values())


_paper_cache = {}


def paper_of(it):
    pp = resolve(it.get("paper_path"))
    if not pp:
        return None
    if pp not in _paper_cache:
        _paper_cache[pp] = json.load(open(pp, encoding="utf-8"))
    return _paper_cache[pp]


print("Gốc dataset:", ROOT)
json_files = sorted(ROOT.glob("*.json"))
print("Các file JSON ở gốc:", [p.name for p in json_files])
print("Số file papers/:", len(list((ROOT / "papers").glob("*.json"))))
print("Số ảnh images/:", len(list((ROOT / "images").glob("*"))))

for path in json_files:
    items = load(path)
    if not items or not isinstance(items[0], dict):
        continue
    print(f"\n=== {path.name}: {len(items)} mẫu")
    keys = collections.Counter(k for it in items for k in it)
    print("Tần suất các trường:", dict(keys))
    print("Mẫu đầu tiên:")
    for k, v in items[0].items():
        print(f"  {k:<22} {type(v).__name__:<6} {repr(v)[:110]}")
    print("claim_type:", collections.Counter(it.get("claim_type") for it in items))
    print("label (giá trị, kiểu):", collections.Counter((repr(it.get("label")), type(it.get("label")).__name__) for it in items))
    print("label theo claim_type:", dict(collections.Counter((it.get("claim_type"), it.get("label")) for it in items)))
    print("Trường có thể rò đáp án (KHÔNG được đưa vào prompt):", [k for k in LEAK_FIELDS if k in keys])

    missing, ok_paper, ok_img, n_img = collections.Counter(), 0, 0, 0
    id_ok, id_total, id_bad = 0, 0, []
    for it in items:
        pair = it.get("claim_type") not in ("direct", "analytical")
        need = REQ_COMMON + (REQ_PAIR if pair else REQ_SINGLE)
        for k in need:
            if k not in it:
                missing[k] += 1
        ok_paper += resolve(it.get("paper_path")) is not None
        for k in ("image_path", "item1_path", "item2_path"):
            if k in it:
                n_img += 1
                ok_img += resolve(it[k]) is not None
        # khớp ID bằng chứng với khóa tables / image_paths của bài (code gốc dùng item làm khóa)
        paper = paper_of(it)
        if paper is None:
            continue
        pairs = [(it.get("item1_type"), it.get("item1")), (it.get("item2_type"), it.get("item2"))] if pair \
            else [(it.get("type"), it.get("item"))]
        for typ, iid in pairs:
            id_total += 1
            table = paper.get("tables" if typ == "table" else "image_paths", {}) or {}
            if str(iid) in table or iid in table:
                id_ok += 1
            elif len(id_bad) < 5:
                id_bad.append((it.get("paperid"), typ, iid))
    print("Trường bị thiếu:", dict(missing) or "không")
    print(f"paper_path tìm thấy: {ok_paper}/{len(items)} | ảnh tìm thấy: {ok_img}/{n_img}")
    print(f"ID bằng chứng khớp khóa tables/image_paths: {id_ok}/{id_total}", "| ví dụ lệch:", id_bad or "không")
    print("section kiểu:", collections.Counter(type(it.get("section")).__name__ for it in items))

    # Kích thước ngữ cảnh (trên 200 mẫu đầu)
    paras, tabs, figs, charts, ctx_chars = [], [], [], [], []
    for it in items[:200]:
        paper = paper_of(it)
        if not paper:
            continue
        sec = it.get("section", [])
        sec = sec.split() if isinstance(sec, str) else sec
        tops = {s.split(".")[0] for s in sec}
        chosen = [s for s in paper.get("sections", []) if s["section_id"].split(".")[0] in tops]
        paras.append(sum(len([x for x in s["text"].split("\n") if x.strip()]) for s in chosen))
        ctx_chars.append(sum(len(s["section_name"]) + len(s["text"]) + 2 for s in chosen))
        tabs.append(len(paper.get("tables", {}) or {}))
        figs.append(len(paper.get("image_paths", {}) or {}))
        charts.append(len(paper.get("Chart", []) or []))
    if paras:
        f = lambda xs: f"TB {statistics.mean(xs):.1f} | trung vị {statistics.median(xs)} | max {max(xs)}"
        print("Đoạn văn trong các mục đưa vào ngữ cảnh:", f(paras))
        print("Số ký tự ngữ cảnh (≈ token×4):", f(ctx_chars))
        print("Số bảng trong cả bài:", f(tabs))
        print("Số hình trong cả bài:", f(figs), "| trong đó biểu đồ:", f(charts))
