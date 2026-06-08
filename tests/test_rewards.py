"""Verifiable reward: answer extraction + equivalence (Sec. 2.2)."""

from reval.rewards import extract_answer, extract_boxed, is_equivalent, math_reward


def test_extract_boxed_balanced():
    assert extract_boxed("the answer is \\boxed{42}.") == "42"
    assert extract_boxed("\\boxed{\\frac{1}{2}}") == "\\frac{1}{2}"
    # last boxed wins
    assert extract_boxed("\\boxed{1} then \\boxed{2}") == "2"
    assert extract_boxed("no box here") is None


def test_extract_answer_fallbacks():
    assert extract_answer("blah \\boxed{7}") == "7"
    assert extract_answer("The final answer is 13").strip() == "13"
    assert extract_answer("after work we get 99") == "99"


def test_equivalence():
    assert is_equivalent("42", "42")
    assert is_equivalent("042", "42")           # numeric normalization
    assert is_equivalent("1,000", "1000")       # thousands separators
    assert is_equivalent("1/2", "0.5")          # fraction == decimal
    assert is_equivalent("\\frac{1}{2}", "0.5")
    assert not is_equivalent("41", "42")
    assert not is_equivalent(None, "42")


def test_math_reward():
    assert math_reward("reasoning... \\boxed{42}", "42") == 1.0
    assert math_reward("reasoning... \\boxed{41}", "42") == 0.0
