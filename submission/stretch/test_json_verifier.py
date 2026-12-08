import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent))
from json_verifier import parse_json_answer, verify_json  # noqa: E402


def test_valid_outputs_accepted():
    assert verify_json('{"net_quantity": 135}', "135") == 1.0
    assert verify_json(' {"net_quantity": -24}\n', "-24") == 1.0, "Số âm và whitespace hai đầu hợp lệ."
    assert verify_json('{"net_quantity": 0}', "0") == 1.0


def test_wrong_value_rejected():
    assert verify_json('{"net_quantity": 134}', "135") == 0.0


@pytest.mark.parametrize("text", [
    '{"net_quantity": 1, "net_quantity": 135}',
    '{"net_quantity": 135, "net_quantity": 1}',
    '{"net_quantity": {"net_quantity": 1, "net_quantity": 2}}',
])
def test_duplicate_keys_rejected(text):
    assert verify_json(text, "135") == 0.0
    assert parse_json_answer(text) is None


@pytest.mark.parametrize("text,answer", [
    ('{"net_quantity": true}', "1"),
    ('{"net_quantity": false}', "0"),
])
def test_bool_rejected(text, answer):
    assert verify_json(text, answer) == 0.0, "True == 1 trong Python nhưng không phải số nguyên."


@pytest.mark.parametrize("text", [
    '{"net_quantity": "135"}', '{"net_quantity": 135.0}', '{"net_quantity": 1.35e2}',
    '{"net_quantity": null}', '{"net_quantity": [135]}', '{"net_quantity": NaN}',
    '{"net_quantity": 0135}', '{"net_quantity": -0}', '{"net_quantity": +135}',
    '{"net_quantity": 135, "note": "x"}', '{"other": 135}', '[135]', '135', '',
    'Kết quả: {"net_quantity": 135}', '{"net_quantity": 135} thêm chữ',
    '```json\n{"net_quantity": 135}\n```', '{"net_quantity": 135',
])
def test_contract_violations_rejected(text):
    assert verify_json(text, "135") == 0.0


def test_truncated_and_bad_args():
    assert verify_json('{"net_quantity": 135}', "135", truncated=True) == 0.0
    assert verify_json('{"net_quantity": 135}', "0135") == 0.0
    assert verify_json(None, "135") == 0.0
    assert verify_json('{"net_quantity": 135}', 135) == 0.0
