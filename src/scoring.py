"""Trình chấm dùng chung cho mọi thí nghiệm của nhóm (E0, khuôn Table 4, pipeline sciverx).

- orig: đúng logic acc_evaluation.py của SciVer ("yes" ở bất kỳ đâu trong câu trả lời).
- strict_v1: bản chặt đầu tiên (dùng trong E0_REPORT bản đầu).
- strict_v2: gộp v1 với pred_new của sciverx (Vương): đọc kết luận CUỐI cùng sau "final answer (is)" hoặc
  "answer", chấp nhận **, dấu nháy, ngoặc, $ và "Answer:"/"$ANSWER" lồng nhau.
  Thiết kế CHỈ dựa trên câu trả lời của valset (quy ước nhóm: không dùng test để thiết kế).
Không đọc được kết luận → None → tính là sai.
"""
import re

_V1 = re.compile(r"(?:final\s+answer\s+is|answer)\s*\**\s*:?\s*\**\s*(?:answer\s*:\s*\**\s*)?(yes|no)\b",
                 re.IGNORECASE)

_V2 = re.compile(
    r"(?:final\s+answer(?:\s+is)?|answer)"      # mốc: "final answer (is)" hoặc "answer"
    r"[\s*_]*[:：]?[\s*_]*"                       # **: , : , khoảng trắng, xuống dòng
    r"(?:\$?answer[\s*_]*[:：]?[\s*_]*)?"         # "Answer:" hoặc "$ANSWER" lồng bên trong
    r"[(\[\"'`$\s*_]*"                            # nháy, ngoặc, $, **, _ (in nghiêng)
    r"(yes|no)\b",
    re.IGNORECASE,
)


def orig_pred(r):
    """Đúng logic acc_evaluation.py: có 'yes' ở bất kỳ đâu → True, không có → False.
    Câu trả lời rỗng/None → None (tính là sai với cả hai nhãn), vì acc_evaluation.py chỉ cộng điểm
    khi `item["response"]` khác rỗng. Trước 03/12/2026 hàm này trả False cho câu rỗng (đúng nếu nhãn False);
    chấm lại E0 val/test và Table 4 cho cùng điểm vì không có câu rỗng nào mang nhãn False."""
    if not r:
        return None
    return "yes" in r.lower()


def strict_v1(r):
    if not r:
        return None
    m = _V1.findall(r)
    return m[-1].lower() if m else None


def strict_v2(r):
    if not r:
        return None
    last = None
    for m in _V2.finditer(r):
        last = m
    return last.group(1).lower() if last else None


def correct(pred, label):
    """pred: 'yes'/'no'/None (chặt) hoặc bool/None (gốc). None luôn là sai."""
    if isinstance(pred, bool):
        return pred == (label is True)
    return pred is not None and (pred == "yes") == (label is True)
