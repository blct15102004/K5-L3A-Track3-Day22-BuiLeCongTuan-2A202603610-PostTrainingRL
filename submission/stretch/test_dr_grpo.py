import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent))
from dr_grpo import dr_grpo_advantages, dr_grpo_aggregate  # noqa: E402
from rlvr.objectives import aggregate_loss, group_advantages  # noqa: E402

ROWS = [[-0.5, -0.5], [0.5, 0.5, 0.5, 0.5]]
ONES = [[1, 1], [1, 1, 1, 1]]


def test_advantage_hand_calculation():
    """Tính tay: mean = 0,5 nên advantage = r - 0,5 = ±0,5 (không chia std)."""
    adv, zero_std = dr_grpo_advantages([1, 0, 0, 1], 4)
    assert adv == pytest.approx([0.5, -0.5, -0.5, 0.5]) and zero_std == 0.0
    grpo_adv, _ = group_advantages([1, 0, 0, 1], 4)
    assert grpo_adv[0] == pytest.approx(0.865875430, abs=1e-6), "GRPO chia std mẫu 0,577 nên ≈ ±0,866."
    assert abs(adv[0]) < abs(grpo_adv[0]), "Dr.GRPO không phóng đại nhóm std nhỏ."


def test_aggregate_hand_calculation():
    """Tổng loss = -1 + 2 = 1; chia 2 completion × max_len 4 = 8 cho 0,125."""
    assert dr_grpo_aggregate(ROWS, ONES, 4) == pytest.approx(0.125)
    assert aggregate_loss(ROWS, ONES, "grpo") == pytest.approx(0.0), "GRPO: (-0,5 + 0,5) / 2."
    assert aggregate_loss(ROWS, ONES, "dapo") == pytest.approx(1 / 6), "DAPO: 1 / 6 token."


def test_long_completion_not_downweighted():
    """Dr.GRPO: trọng số mỗi token không phụ thuộc độ dài completion."""
    short, long_ = [[1.0]], [[1.0] * 4]
    one, four = [[1]], [[1] * 4]
    assert dr_grpo_aggregate(short, one, 4) == pytest.approx(0.25)
    assert dr_grpo_aggregate(long_, four, 4) == pytest.approx(1.0), "Token dài vẫn góp 0,25 mỗi token."
    assert aggregate_loss(short, one, "grpo") == aggregate_loss(long_, four, "grpo") == 1.0, "GRPO triệt tiêu khác biệt."


def test_mask_and_bad_args():
    assert dr_grpo_aggregate([[1.0, 5.0]], [[1, 0]], 2) == pytest.approx(0.5)
    for args in (([], [], 4), ([[1.0]], [[1]], 0), ([[1.0]], [[1]], True), ([[1.0, 2.0]], [[1]], 4)):
        with pytest.raises(ValueError):
            dr_grpo_aggregate(*args)
