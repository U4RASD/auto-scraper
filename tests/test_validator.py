"""Unit tests for core.validator helpers."""
import pytest

from core.validator import compare_to_truth, has_meaningful_data


class TestHasMeaningfulData:
    @pytest.mark.parametrize(
        "value",
        [
            None,
            "",
            "   ",
            "\n\t",
            {},
            [],
            (),
            {"title": "", "levels": {}},           # the real-world bug case
            {"a": None, "b": "", "c": {}, "d": []},
            {"a": {"b": {"c": ""}}},                # nested all-empty
            [None, "", {}, []],
            [{"x": ""}, {"y": None}],
        ],
    )
    def test_empty_is_not_meaningful(self, value):
        assert has_meaningful_data(value) is False

    @pytest.mark.parametrize(
        "value",
        [
            "x",
            "  hello  ",
            0,                                      # a number is a real value
            0.0,
            False,                                  # so is a boolean
            True,
            42,
            {"title": "Flowers", "levels": {}},     # one non-empty leaf is enough
            {"a": "", "b": "value"},
            {"a": {"b": {"c": "deep"}}},
            ["", "found"],
            [{"x": ""}, {"y": "z"}],
            {"levels": {"L1": {"text": "body", "audio": None}}},
        ],
    )
    def test_present_leaf_is_meaningful(self, value):
        assert has_meaningful_data(value) is True


class TestCompareToTruthUnaffected:
    """has_meaningful_data must not change existing truth comparison behavior."""

    def test_match(self):
        assert compare_to_truth({"a": "X", "b": "Y"}, {"a": "x"})["match"] is True

    def test_mismatch(self):
        diff = compare_to_truth({"a": "Z"}, {"a": "x"})
        assert diff["match"] is False
