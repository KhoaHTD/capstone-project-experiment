"""So verdict 20 claim parity: Original(Table4) vs Original(chạy lại) vs IMG(pipeline Vương)."""
import json, os, sys
sys.path.insert(0, "/mnt/d/FPTU/Capstone/test/src")
from scoring import orig_pred, strict_v2
H = os.path.expanduser("~/capstone-sciver")
RUN = "/mnt/d/FPTU/Capstone/test/external/sciver_pilot_x1/outputs/runs/20261209_x1_khoa_t0_parity_validation_2ee0064b"
t4 = {int(q["_idx"]): q for q in json.load(open(f"{H}/outputs/table4_qwen7b_t0/original/Qwen2.5-VL-7B-Instruct.json"))}
sub = json.load(open(f"{H}/data/subsets/parity20_valset.json"))
new = {}
for q in json.load(open(f"{H}/outputs/noise_orig20_t0/Qwen2.5-VL-7B-Instruct.json")):
    cid = q.get("claim_id") or sub[int(q["_idx"])]["claim_id"]
    new[int(cid.split("-")[1])] = q
img = {int(json.loads(l)["claim_id"].split("-")[1]): json.loads(l) for l in open(f"{RUN}/IMG/verifier_outputs.jsonl")}
ids = sorted(new)
def v(r): return strict_v2(r or "")
def o(r): return orig_pred(r or "")
same_txt = sum((t4[i]["response"] or "") == (new[i]["response"] or "") for i in ids)
print(f"n={len(ids)} | text giống hệt Orig-vs-Orig: {same_txt}/{len(ids)}")
for name, f in (("v2", v), ("orig", o)):
    a = sum(f(t4[i]["response"]) == f(new[i]["response"]) for i in ids)
    b = sum(f(t4[i]["response"]) == f(img[i]["response"]) for i in ids)
    c = sum(f(new[i]["response"]) == f(img[i]["response"]) for i in ids)
    print(f"[{name}] Orig-vs-Orig {a}/20 | Orig(T4)-vs-IMG {b}/20 | Orig(lại)-vs-IMG {c}/20")
lab = {i: t4[i]["label"] for i in ids}
for nm, d in (("Orig T4", t4), ("Orig lại", new), ("IMG", img)):
    acc = sum((v(d[i]["response"]) == "yes") == (lab[i] is True) and v(d[i]["response"]) is not None for i in ids)
    print(f"acc v2 {nm}: {acc}/20")
print("claim lệch Orig-vs-Orig (v2):", [i for i in ids if v(t4[i]["response"]) != v(new[i]["response"])])
print("claim lệch Orig(T4)-vs-IMG (v2):", [i for i in ids if v(t4[i]["response"]) != v(img[i]["response"])])
def div(a, b):
    a, b = a or "", b or ""
    k = next((j for j in range(min(len(a), len(b))) if a[j] != b[j]), min(len(a), len(b)))
    return k
print("ký tự bắt đầu lệch Orig-vs-Orig:", [div(t4[i]["response"], new[i]["response"]) for i in ids])
