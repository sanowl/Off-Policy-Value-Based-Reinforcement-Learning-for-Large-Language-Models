"""Rule-based verifiable reward ``r_rule`` (Sec. 2.2, RLVR).

For mathematical tasks the reward is computed by deterministic verification:
extract the final answer from the model's response (it is asked to put it in
``\\boxed{...}``) and check mathematical equivalence with the ground truth. The
reward is 1.0 for a correct final answer and 0.0 otherwise -- a sparse,
outcome-level signal in ``[0, 1]``.

The verifier here is dependency-free (string/numeric normalization). If the
optional ``math_verify`` package is installed it is used as a stronger,
symbolic fallback, but it is not required.
"""

from __future__ import annotations

import re
from fractions import Fraction
from typing import Optional

try:  # optional, stronger symbolic checker
    from math_verify import parse as _mv_parse, verify as _mv_verify  # type: ignore

    _HAS_MATH_VERIFY = True
except Exception:  # pragma: no cover - optional dep
    _HAS_MATH_VERIFY = False


_BOXED = re.compile(r"\\boxed\s*{")


def extract_boxed(text: str) -> Optional[str]:
    """Return the content of the last ``\\boxed{...}`` (brace-balanced)."""
    last = None
    for m in _BOXED.finditer(text):
        i = m.end()  # just after the opening brace
        depth = 1
        buf = []
        while i < len(text) and depth > 0:
            c = text[i]
            if c == "{":
                depth += 1
            elif c == "}":
                depth -= 1
                if depth == 0:
                    break
            buf.append(c)
            i += 1
        if depth == 0:
            last = "".join(buf).strip()
    return last


def extract_answer(text: str) -> Optional[str]:
    """Best-effort final-answer extraction from a response.

    Priority: ``\\boxed{}`` -> ``"answer is ..."`` -> last number in the text.
    """
    boxed = extract_boxed(text)
    if boxed is not None:
        return boxed
    m = re.search(r"(?:final answer|answer)\s*(?:is|:|=)?\s*([^\n.]+)", text, re.IGNORECASE)
    if m:
        return m.group(1).strip()
    nums = re.findall(r"-?\d+(?:\.\d+)?(?:/\d+)?", text)
    return nums[-1] if nums else None


def _normalize(s: str) -> str:
    s = s.strip()
    s = s.replace("\\!", "").replace("\\,", "").replace("\\ ", " ").replace("\\%", "%")
    s = s.replace("\\left", "").replace("\\right", "")
    s = s.replace("\\$", "").replace("$", "").replace("%", "")
    s = s.replace("\\dfrac", "\\frac").replace("\\tfrac", "\\frac")
    s = re.sub(r"\\text\s*{[^}]*}", "", s)
    s = s.replace("{", "").replace("}", "")
    s = s.replace(",", "")  # thousands separators
    s = s.strip().rstrip(".")
    return s.lower()


def _to_number(s: str) -> Optional[Fraction]:
    s = s.strip()
    fm = re.fullmatch(r"\\frac(-?\d+)(\d+)", s) or re.fullmatch(r"(-?\d+)\s*/\s*(\d+)", s)
    if fm:
        try:
            return Fraction(int(fm.group(1)), int(fm.group(2)))
        except (ValueError, ZeroDivisionError):
            return None
    try:
        return Fraction(s)
    except (ValueError, ZeroDivisionError):
        return None


def is_equivalent(pred: Optional[str], gold: str) -> bool:
    """Deterministic mathematical-equivalence check between prediction and gold."""
    if pred is None:
        return False
    if _HAS_MATH_VERIFY:
        try:
            return bool(_mv_verify(_mv_parse(gold), _mv_parse(pred)))
        except Exception:
            pass  # fall through to the built-in checker
    p, g = _normalize(pred), _normalize(gold)
    if p == g:
        return True
    pn, gn = _to_number(p), _to_number(g)
    if pn is not None and gn is not None:
        return pn == gn
    return False


def math_reward(response: str, gold_answer: str) -> float:
    """``r_rule``: 1.0 if the response's final answer matches gold, else 0.0."""
    return 1.0 if is_equivalent(extract_answer(response), gold_answer) else 0.0
