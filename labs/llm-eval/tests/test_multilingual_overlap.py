"""Unicode controls for both offline answer metrics."""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from eval_metrics.answer_quality import token_f1
from eval_metrics.faithfulness import faithfulness_score


@pytest.mark.parametrize(
    ("answer", "other"),
    [("दिल्ली", "मुंबई"), ("दिल्ली", ""), ("東京", "大阪"), ("काला", "किला")],
)
def test_distinct_answers_keep_their_letters_and_vowel_marks(answer, other):
    assert token_f1(answer, other) == 0.0
    assert faithfulness_score(answer, [answer]) == 1.0
    assert faithfulness_score(answer, [other]) == 0.0


def test_mixed_script_overlap_and_repeated_words():
    assert token_f1("city दिल्ली", "city मुंबई") == 0.5
    assert faithfulness_score("city दिल्ली", ["city मुंबई"]) == 0.5
    assert token_f1("दिल्ली दिल्ली", "दिल्ली") == pytest.approx(2 / 3)


def test_canonically_equivalent_spellings_match():
    assert token_f1("CAFÉ", "cafe\u0301") == 1.0
    assert faithfulness_score("CAFÉ", ["cafe\u0301"]) == 1.0
