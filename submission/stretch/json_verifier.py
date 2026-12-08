"""S3: verifier cho đầu ra JSON có trường `net_quantity` (chỉ dùng thư viện chuẩn)."""

import json
import re

_C0_INT_RE = re.compile(r"0|-?[1-9][0-9]*", re.ASCII)
FIELD = "net_quantity"


class _DuplicateKey(ValueError):
    pass


def _reject_duplicates(pairs):
    keys = [key for key, _ in pairs]
    if len(keys) != len(set(keys)):
        raise _DuplicateKey("duplicate key")
    return dict(pairs)


def _reject_constant(name):
    raise ValueError(f"non-finite constant {name}")


def parse_json_answer(text: str):
    """Trả int của `net_quantity` hoặc None nếu đầu ra sai hợp đồng.

    Hợp đồng: toàn bộ text (bỏ whitespace hai đầu) là đúng một object JSON có
    đúng một khóa `net_quantity`; giá trị là số nguyên JSON chuẩn. Từ chối:
    khóa trùng (ở mọi cấp), bool (True/False là int trong Python), số thực
    (12.0, 1e2), chuỗi ("12"), null, NaN/Infinity, khóa thừa, text thừa
    ngoài JSON, số 0 đầu và -0.
    """
    if not isinstance(text, str):
        return None
    try:
        data = json.loads(text.strip(), object_pairs_hook=_reject_duplicates,
                          parse_constant=_reject_constant)
    except (ValueError, RecursionError):
        return None
    if not isinstance(data, dict) or set(data) != {FIELD}:
        return None
    value = data[FIELD]
    if isinstance(value, bool) or not isinstance(value, int):
        return None
    if _C0_INT_RE.fullmatch(str(value)) is None:
        return None
    return value


def verify_json(text: str, answer: str, truncated: bool = False) -> float:
    """1.0 khi JSON hợp lệ, `net_quantity` khớp answer (chuỗi số nguyên chuẩn) và không bị cắt."""
    if not isinstance(text, str) or not isinstance(answer, str) or not isinstance(truncated, bool):
        return 0.0
    if truncated or _C0_INT_RE.fullmatch(answer) is None:
        return 0.0
    value = parse_json_answer(text)
    return 1.0 if value is not None and str(value) == answer else 0.0
