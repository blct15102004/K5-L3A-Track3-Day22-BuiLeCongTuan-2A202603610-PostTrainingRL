"""Pass-at-k and paired, family-stratified intervals."""

import math
import random


def _is_int(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_finite_num(value: object) -> bool:
    return not isinstance(value, bool) and isinstance(value, (int, float)) and math.isfinite(value)


def pass_at_k(n: int, c: int, k: int) -> float:
    """Trả ước lượng pass@k, xem slide 89–90.

    n, c, k là int, không nhận bool. Đòi 1 ≤ k ≤ n và 0 ≤ c ≤ n,
    ngoài miền gây ValueError. Lấy một trừ xác suất rút k mẫu sai
    không hoàn lại trong n mẫu có c đúng, xác suất đó bằng 0 khi n-c < k.
    Trả float. Ví dụ n=4, c=2, k=2 cho 5/6.
    """
    if not (_is_int(n) and _is_int(c) and _is_int(k)):
        raise ValueError("n, c, k must be ints")
    if not (1 <= k <= n) or not (0 <= c <= n):
        raise ValueError("Require 1 <= k <= n and 0 <= c <= n")
    if n - c < k:
        return 1.0
    return 1.0 - (math.comb(n - c, k) / math.comb(n, k))


def paired_bootstrap(a: dict[str, float], b: dict[str, float], families: dict[str, str],
                     iters: int = 2000, seed: int = 2209) -> tuple[float, float, float]:
    """Trả (mean(a-b), lo 95%, hi 95%), xem slide 90 và 93.

    Ba dict phải có cùng tập ID str khác rỗng và ít nhất một ID. a và b
    chứa số hữu hạn, families chứa tên họ str khác rỗng. iters là int
    dương, seed là int, không nhận bool cho tham số số. Đầu vào sai gây
    ValueError. Sắp họ rồi ID theo thứ tự từ điển. Trong mỗi vòng, từ
    cùng một random.Random(seed), mỗi họ m ID lấy m lần với hoàn lại
    bằng randrange(m), dùng cùng ID cho a và b. Tính trung bình delta
    trên toàn bộ ID đã lấy, nên họ góp theo số ID của nó. Điểm ước lượng
    dùng toàn bộ cặp gốc, không lấy trung bình các vòng.
    Sắp các trung bình vòng, dùng chỉ số zero-based ceil(p*iters)-1 với
    p=0.025 và 0.975, không nội suy hay làm tròn giá trị trả về. Với
    2000 vòng, chỉ số là 49 và 1949. Nếu mọi delta là 0.25, cả ba số
    trả về đều bằng 0.25, kể cả họ một phần tử.
    """
    if not (isinstance(a, dict) and isinstance(b, dict) and isinstance(families, dict)):
        raise ValueError("a, b, families must be dicts")
    if not a or set(a.keys()) != set(b.keys()) or set(a.keys()) != set(families.keys()):
        raise ValueError("a, b, families must be non-empty dicts with identical keys")
    if not _is_int(iters) or iters <= 0:
        raise ValueError("iters must be a positive int")
    if not _is_int(seed):
        raise ValueError("seed must be an int")

    by_family: dict[str, list[str]] = {}
    for row_id in sorted(a.keys()):
        if not isinstance(row_id, str) or not row_id:
            raise ValueError("IDs must be non-empty strs")
        if not _is_finite_num(a[row_id]) or not _is_finite_num(b[row_id]):
            raise ValueError("Scores in a and b must be finite numbers")
        fam = families[row_id]
        if not isinstance(fam, str) or not fam:
            raise ValueError("Family names must be non-empty strs")
        by_family.setdefault(fam, []).append(row_id)

    fam_deltas: list[list[float]] = [
        [float(a[rid]) - float(b[rid]) for rid in by_family[fam]]
        for fam in sorted(by_family.keys())
    ]
    all_deltas = [d for grp in fam_deltas for d in grp]
    total_n = len(all_deltas)
    point_est = sum(all_deltas) / total_n

    rng = random.Random(seed)
    boot_means: list[float] = []
    for _ in range(iters):
        total = 0.0
        for grp in fam_deltas:
            m = len(grp)
            for _ in range(m):
                total += grp[rng.randrange(m)]
        boot_means.append(total / total_n)

    boot_means.sort()
    lo_idx = math.ceil(0.025 * iters) - 1
    hi_idx = math.ceil(0.975 * iters) - 1
    return (point_est, boot_means[lo_idx], boot_means[hi_idx])


def _compute_group_metrics(group_rows: list[dict], k_vals: list[int]) -> dict:
    by_id: dict[str, list[dict]] = {}
    for row in group_rows:
        by_id.setdefault(row["id"], []).append(row)

    num_ids = len(by_id)
    result = {}
    for k in k_vals:
        pass_sum = 0.0
        for id_rows in by_id.values():
            reg = [r for r in id_rows if not r["greedy"]]
            c = sum(r["correct"] for r in reg)
            pass_sum += pass_at_k(len(reg), c, k)
        result[f"pass_at_{k}"] = pass_sum / num_ids

    greedy_rows = [r for r in group_rows if r["greedy"]]
    total_rows = len(group_rows)
    result["greedy_accuracy"] = sum(r["correct"] for r in greedy_rows) / len(greedy_rows)
    result["format_rate"] = sum(1.0 if r["formatted"] else 0.0 for r in group_rows) / total_rows
    result["truncation_rate"] = sum(1.0 if r["truncated"] else 0.0 for r in group_rows) / total_rows
    result["mean_length"] = sum(r["length"] for r in group_rows) / total_rows
    return result


def summarize(rows: list[dict], k_list=(1, 4)) -> dict:
    """Gộp completion đã chấm theo checkpoint và họ, xem slide 87–91.

    Mỗi dòng có checkpoint, family, id là str khác rỗng, sample_idx
    int không âm, greedy/formatted/truncated là bool, correct là int 0
    hoặc 1, length là int không âm. Mỗi cặp checkpoint và id có một họ,
    ít nhất một mẫu thường và đúng một greedy. Không trùng sample_idx
    trong cặp. k_list là dãy int dương duy nhất, k ≤ số mẫu thường của
    mọi cặp. Schema hoặc miền sai gây ValueError. Rows rỗng trả {}.
    Trả dict checkpoint theo thứ tự tên. Mỗi checkpoint có pass_at_<k>
    (trung bình đều pass@k của từng id trên mẫu thường), greedy_accuracy
    (trung bình correct trên greedy), format_rate, truncation_rate và
    mean_length (trung bình đều trên mọi dòng gồm greedy), và by_family.
    by_family sắp theo tên họ và dùng các khóa số tương tự trên mỗi họ.
    Không làm tròn. Ví dụ bốn mẫu thường, hai correct, một greedy đúng
    có pass_at_1=0.5, pass_at_4=1.0 và greedy_accuracy=1.0.
    """
    if not isinstance(rows, list):
        raise ValueError("rows must be a list")
    k_vals = list(k_list)
    if not k_vals or any(not _is_int(k) or k <= 0 for k in k_vals) or len(set(k_vals)) != len(k_vals):
        raise ValueError("k_list must be a non-empty sequence of unique positive ints")

    if not rows:
        return {}

    by_ckpt: dict[str, list[dict]] = {}
    pair_meta: dict[tuple[str, str], dict] = {}

    for row in rows:
        if not isinstance(row, dict):
            raise ValueError("Each row must be a dict")
        ckpt = row.get("checkpoint")
        fam = row.get("family")
        row_id = row.get("id")
        sample_idx = row.get("sample_idx")
        greedy = row.get("greedy")
        formatted = row.get("formatted")
        truncated = row.get("truncated")
        correct = row.get("correct")
        length = row.get("length")

        if not (isinstance(ckpt, str) and ckpt and isinstance(fam, str) and fam and isinstance(row_id, str) and row_id):
            raise ValueError("checkpoint, family, and id must be non-empty strs")
        if not _is_int(sample_idx) or sample_idx < 0:
            raise ValueError("sample_idx must be a non-negative int")
        if not (isinstance(greedy, bool) and isinstance(formatted, bool) and isinstance(truncated, bool)):
            raise ValueError("greedy, formatted, and truncated must be bools")
        if not _is_int(correct) or correct not in (0, 1):
            raise ValueError("correct must be int 0 or 1")
        if not _is_int(length) or length < 0:
            raise ValueError("length must be a non-negative int")

        pair_key = (ckpt, row_id)
        meta = pair_meta.get(pair_key)
        if meta is None:
            meta = {"family": fam, "sample_idxs": set(), "reg_count": 0, "greedy_count": 0}
            pair_meta[pair_key] = meta
        else:
            if meta["family"] != fam:
                raise ValueError(f"Conflicting family for {pair_key}")
        if sample_idx in meta["sample_idxs"]:
            raise ValueError(f"Duplicate sample_idx {sample_idx} for {pair_key}")
        meta["sample_idxs"].add(sample_idx)
        if greedy:
            meta["greedy_count"] += 1
        else:
            meta["reg_count"] += 1

        by_ckpt.setdefault(ckpt, []).append(row)

    max_k = max(k_vals)
    for pair_key, meta in pair_meta.items():
        if meta["greedy_count"] != 1:
            raise ValueError(f"Pair {pair_key} must have exactly 1 greedy sample")
        if meta["reg_count"] < 1 or meta["reg_count"] < max_k:
            raise ValueError(f"Pair {pair_key} has too few regular samples for k={max_k}")

    summary = {}
    for ckpt in sorted(by_ckpt.keys()):
        ckpt_rows = by_ckpt[ckpt]
        ckpt_stats = _compute_group_metrics(ckpt_rows, k_vals)
        by_fam: dict[str, list[dict]] = {}
        for row in ckpt_rows:
            by_fam.setdefault(row["family"], []).append(row)
        ckpt_stats["by_family"] = {
            fam: _compute_group_metrics(by_fam[fam], k_vals)
            for fam in sorted(by_fam.keys())
        }
        summary[ckpt] = ckpt_stats

    return summary
