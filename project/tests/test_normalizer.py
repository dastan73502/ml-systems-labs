"""Lab 11 hardening: input normalization of categorical fields."""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from model import InputNormalizer  # noqa: E402

NORM = InputNormalizer()


@pytest.mark.parametrize("col, raw, canon", [
    ("workclass", "private", "Private"),
    ("workclass", "SELF EMP INC", "Self-emp-inc"),
    ("marital-status", "Married civ spouse", "Married-civ-spouse"),
    ("occupation", "  Exec-managerial ", "Exec-managerial"),
    ("native-country", "united_states", "United-States"),
    ("sex", "female", "Female"),
    ("occupation", "?", "?"),
])
def test_variants_map_to_training_vocabulary(col, raw, canon):
    out, unknown = NORM.normalize([{col: raw}])
    assert unknown == [] and out[0][col] == canon


def test_unknown_value_is_reported_and_treated_as_missing():
    out, unknown = NORM.normalize([{"native-country": "Atlantis", "sex": "Male"}])
    assert unknown == [(0, "native-country", "Atlantis")]
    assert out[0] == {"native-country": "?", "sex": "Male"}


def test_numeric_fields_untouched():
    out, _ = NORM.normalize([{"age": 39, "hours-per-week": 40}])
    assert out[0] == {"age": 39, "hours-per-week": 40}
