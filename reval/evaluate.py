"""Benchmark evaluation (Sec. 5.1).

Reports ``avg@k`` (mean correctness over ``k`` sampled responses per prompt),
following Luo et al. (2025). Large benchmarks are sub-sampled to ``eval_cap``
prompts to keep evaluation time manageable (Appendix A).
"""

from __future__ import annotations

import random
from typing import Dict, List

import torch

from .data import Example, load_dataset_examples
from .rewards import math_reward
from .rollout import generate_hf, render_prompt


@torch.no_grad()
def evaluate_benchmark(
    model,
    tokenizer,
    examples: List[Example],
    cfg,
    device,
) -> float:
    """``avg@k`` accuracy over a list of examples."""
    if not examples:
        return float("nan")
    model.eval()
    prompt_ids_batch = [render_prompt(tokenizer, ex, cfg.prompt_template) for ex in examples]
    responses_batch = generate_hf(
        model,
        tokenizer,
        prompt_ids_batch,
        rollouts_per_prompt=cfg.eval_samples_per_prompt,
        max_new_tokens=cfg.max_new_tokens,
        temperature=cfg.temperature,
        top_p=cfg.top_p,
        device=device,
        max_prompt_len=cfg.max_prompt_len,
    )
    total, correct = 0, 0.0
    for ex, responses in zip(examples, responses_batch):
        for resp_ids in responses:
            text = tokenizer.decode(resp_ids, skip_special_tokens=True)
            correct += math_reward(text, ex.answer)
            total += 1
    return 100.0 * correct / max(total, 1)


def evaluate_all(model, tokenizer, cfg, device) -> Dict[str, float]:
    """Evaluate over every configured benchmark and return scores + average.

    A benchmark is included only if a data source is given in ``cfg.eval_sources``
    (a JSONL path or HF id). Missing benchmarks are skipped.
    """
    rng = random.Random(cfg.seed)
    scores: Dict[str, float] = {}
    for name in cfg.eval_benchmarks:
        source = cfg.eval_sources.get(name)
        if not source:
            continue
        examples = load_dataset_examples(source, split="test", limit=None, seed=cfg.seed)
        if len(examples) > cfg.eval_cap:
            examples = rng.sample(examples, cfg.eval_cap)
        scores[name] = evaluate_benchmark(model, tokenizer, examples, cfg, device)
    if scores:
        scores["avg"] = sum(scores.values()) / len(scores)
    return scores
