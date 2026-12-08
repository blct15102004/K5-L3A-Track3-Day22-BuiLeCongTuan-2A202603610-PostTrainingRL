"""S4: biến thể objective Dr. GRPO (Liu et al., 2025) so với GRPO và DAPO.

Dr. GRPO bỏ hai thiên lệch của GRPO:
  1. Không chia advantage cho std nhóm (`scale="none"`), tránh phóng đại nhóm có std nhỏ.
  2. Không chia loss theo độ dài từng completion; chia tổng token loss cho hằng số
     (số completion × max_len), nên completion dài không bị giảm trọng số mỗi token.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from rlvr.objectives import aggregate_loss, group_advantages  # noqa: E402


def dr_grpo_advantages(rewards, G):
    return group_advantages(rewards, G, scale="none")


def dr_grpo_aggregate(per_token, mask, max_len):
    """Tổng token loss có mask chia cho (số completion × max_len)."""
    if not isinstance(max_len, int) or isinstance(max_len, bool) or max_len <= 0:
        raise ValueError("max_len must be a positive int")
    if not per_token or len(per_token) != len(mask):
        raise ValueError("per_token and mask must be non-empty and aligned")
    total = 0.0
    for losses, keep in zip(per_token, mask):
        if len(losses) != len(keep):
            raise ValueError("row length mismatch")
        total += sum(float(x) for x, m in zip(losses, keep) if m == 1)
    return total / (len(per_token) * max_len)


if __name__ == "__main__":
    # Ví dụ tính tay: rewards [1, 0, 0, 1], G = 4.
    advantages, zero_std = dr_grpo_advantages([1, 0, 0, 1], 4)
    print("Dr.GRPO advantages:", advantages, "zero_std:", zero_std)
    print("GRPO advantages   :", group_advantages([1, 0, 0, 1], 4)[0])
    rows = [[-0.5, -0.5], [0.5, 0.5, 0.5, 0.5]]
    ones = [[1] * len(r) for r in rows]
    print("GRPO", aggregate_loss(rows, ones, "grpo"), "DAPO", aggregate_loss(rows, ones, "dapo"),
          "Dr.GRPO(max_len=4)", dr_grpo_aggregate(rows, ones, 4))
