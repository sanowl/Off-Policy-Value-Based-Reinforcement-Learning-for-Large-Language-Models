"""Datasets and prompt templates.

Training prompts come from a math dataset (the paper uses DeepScaleR, Luo et al.,
2025). We support three sources, in order of preference:

1. an explicit JSONL file of ``{"question": ..., "answer": ...}`` records;
2. a HuggingFace ``datasets`` hub id (e.g. ``"agentica-org/DeepScaleR-Preview-Dataset"``,
   ``"openai/gsm8k"``) if the ``datasets`` library is installed;
3. a small built-in arithmetic set, so the pipeline is fully offline-runnable.

Prompt templates follow Figures 12-13 of the paper.
"""

from __future__ import annotations

import json
import random
from dataclasses import dataclass
from typing import List, Optional


# --------------------------------------------------------------------------- #
# Prompt templates (Appendix F, Fig. 12-13)
# --------------------------------------------------------------------------- #
# DeepSeek-R1-Distill-Qwen-1.5B: no system prompt; instruction in the user turn;
# assistant turn primed with "<think>".
DPSK_USER = "{question} Let's think step by step and output the final answer within \\boxed{{}}."
DPSK_ASSISTANT_PREFIX = "<think>"

# Qwen2.5-Math-7B: a system prompt plus the same user instruction.
QWEN_SYSTEM = "Please reason step by step, and put your final answer within \\boxed{}."
QWEN_USER = "{question} Let's think step by step and output the final answer within \\boxed{{}}"


def build_chat(question: str, template: str):
    """Return chat ``messages`` (and an optional assistant prefix) for a question.

    ``template`` is ``"dpsk"`` or ``"qwen"``. The returned messages are meant to
    be fed through the tokenizer's chat template; ``assistant_prefix`` (if not
    ``None``) is appended to the rendered prompt to prime generation.
    """
    if template == "dpsk":
        messages = [{"role": "user", "content": DPSK_USER.format(question=question)}]
        return messages, DPSK_ASSISTANT_PREFIX
    if template == "qwen":
        messages = [
            {"role": "system", "content": QWEN_SYSTEM},
            {"role": "user", "content": QWEN_USER.format(question=question)},
        ]
        return messages, None
    raise ValueError(f"unknown prompt template: {template}")


# --------------------------------------------------------------------------- #
# Dataset records
# --------------------------------------------------------------------------- #
@dataclass
class Example:
    question: str
    answer: str  # ground-truth final answer (gold)


def _load_jsonl(path: str) -> List[Example]:
    out = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            r = json.loads(line)
            q = r.get("question") or r.get("problem") or r.get("prompt")
            a = str(r.get("answer") if r.get("answer") is not None else r.get("solution", ""))
            out.append(Example(question=q, answer=a))
    return out


def _load_hf(name: str, split: str, limit: Optional[int]) -> List[Example]:
    from datasets import load_dataset  # imported lazily

    cfg = None
    if name == "openai/gsm8k":
        cfg = "main"
    ds = load_dataset(name, cfg, split=split) if cfg else load_dataset(name, split=split)
    out = []
    for r in ds:
        q = r.get("question") or r.get("problem") or r.get("prompt")
        if "answer" in r and name == "openai/gsm8k":
            # gsm8k gold is after the "#### " marker
            a = str(r["answer"]).split("####")[-1].strip()
        else:
            a = str(r.get("answer") if r.get("answer") is not None else r.get("solution", ""))
        if q:
            out.append(Example(question=q, answer=a))
        if limit and len(out) >= limit:
            break
    return out


def _builtin_arithmetic(n: int, seed: int = 0) -> List[Example]:
    """Tiny offline math set so the full loop runs with no downloads."""
    rng = random.Random(seed)
    out = []
    for _ in range(n):
        kind = rng.choice(["add", "sub", "mul"])
        a, b = rng.randint(2, 40), rng.randint(2, 40)
        if kind == "add":
            q, ans = f"What is {a} + {b}?", a + b
        elif kind == "sub":
            a, b = max(a, b), min(a, b)
            q, ans = f"What is {a} - {b}?", a - b
        else:
            a, b = rng.randint(2, 12), rng.randint(2, 12)
            q, ans = f"What is {a} times {b}?", a * b
        out.append(Example(question=q, answer=str(ans)))
    return out


def load_dataset_examples(
    source: str,
    split: str = "train",
    limit: Optional[int] = None,
    seed: int = 0,
) -> List[Example]:
    """Resolve ``source`` into a list of :class:`Example`.

    ``source`` may be a path to a ``.jsonl`` file, a HF hub id, or the literal
    ``"builtin"`` (offline arithmetic set).
    """
    if source == "builtin":
        return _builtin_arithmetic(limit or 256, seed=seed)
    if source.endswith(".jsonl"):
        ex = _load_jsonl(source)
        return ex[:limit] if limit else ex
    return _load_hf(source, split=split, limit=limit)
