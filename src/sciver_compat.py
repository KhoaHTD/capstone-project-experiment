"""Dựng input giống SciVer (utils/input_processing.py, commit 0a97282) nhưng không import vLLM.
KHÔNG thay đổi logic dựng prompt. Khác biệt duy nhất: resolve() để tìm đường dẫn file.
(Theo AGENT_SETUP.md mục 7.1; bỏ phần dựng tin nhắn OpenAI vì nhóm chỉ chạy Qwen local.)"""
import json, os, sys
from pathlib import Path

SCIVER_REPO = Path(os.environ.get("SCIVER_REPO", "third_party/SciVer")).resolve()
DATA_ROOT = Path(os.environ.get("SCIVER_DATA", "data/SciVer")).resolve()
sys.path.insert(0, str(SCIVER_REPO))
# Nạp constant.py theo đường dẫn file để tránh trùng tên với gói "utils" khác trong môi trường
import importlib.util  # noqa: E402
_spec = importlib.util.spec_from_file_location("sciver_constant", SCIVER_REPO / "utils" / "constant.py")
_const = importlib.util.module_from_spec(_spec); _spec.loader.exec_module(_const)
COT_PROMPT, GENERATION_TEMPERATURE, MAX_TOKENS = _const.COT_PROMPT, _const.GENERATION_TEMPERATURE, _const.MAX_TOKENS


def resolve(p):
    q = Path(p)
    for cand in (q, DATA_ROOT / q, DATA_ROOT.parent / q, DATA_ROOT / "papers" / q.name, DATA_ROOT / "images" / q.name):
        if cand.is_file():
            return str(cand)
    raise FileNotFoundError(p)


def prepare_context(paper_path, section_list):
    paper = json.load(open(resolve(paper_path), encoding="utf-8"))
    top_sections = []
    for item in section_list:
        if item.split(".")[0] not in top_sections:
            top_sections.append(item.split(".")[0])
    context = ""
    for sec in paper["sections"]:
        if sec["section_id"].split(".")[0] in top_sections:
            context += sec["section_name"] + ":\n" + sec["text"] + "\n"
    return context


def prepare_caption(paper_path, item_type, item_id):
    paper = json.load(open(resolve(paper_path), encoding="utf-8"))
    if item_type == "chart":
        return paper["image_paths"][item_id]["caption"]
    return paper["tables"][item_id]["capture"]


def prepare_qa_text_input(query, prompt=COT_PROMPT):
    ct = query["claim_type"]
    context = prepare_context(query["paper_path"], query["section"])
    if ct in ("direct", "analytical"):
        caption = prepare_caption(query["paper_path"], query["type"], query["item"])
        return prompt[ct].substitute(claim=query["claim"], context=context, caption=caption)
    c1 = prepare_caption(query["paper_path"], query["item1_type"], query["item1"])
    c2 = prepare_caption(query["paper_path"], query["item2_type"], query["item2"])
    return prompt[ct].substitute(claim=query["claim"], context=context, caption1=c1, caption2=c2)


def image_paths_of(query):
    if query["claim_type"] in ("direct", "analytical"):
        return [query["image_path"]]
    return [query["item1_path"], query["item2_path"]]
