#!/usr/bin/env python
"""Evaluate a checkpoint on math benchmarks (avg@k).

Example
-------
python scripts/evaluate.py --config configs/dpsk_r1_distill_1.5b.yaml \
    --set model_name=outputs/reval/step_650
"""

from __future__ import annotations

import argparse
import ast
import json

from reval.config import Config
from reval.evaluate import evaluate_all
from reval.models import load_policy_and_reference, load_tokenizer, resolve_device


def _parse_value(v: str):
    try:
        return ast.literal_eval(v)
    except (ValueError, SyntaxError):
        return v


def main():
    ap = argparse.ArgumentParser(description="Evaluate a ReVal checkpoint.")
    ap.add_argument("--config", type=str, default=None)
    ap.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE")
    args = ap.parse_args()

    cfg = Config.load(args.config) if args.config else Config()
    overrides = {}
    for item in args.set:
        k, v = item.split("=", 1)
        overrides[k] = _parse_value(v)
    if overrides:
        cfg = cfg.merge_overrides(overrides)

    device = resolve_device(cfg.device)
    tokenizer = load_tokenizer(cfg.model_name)
    policy, _ = load_policy_and_reference(cfg.model_name, cfg.dtype, device, cfg.attn_implementation)
    scores = evaluate_all(policy, tokenizer, cfg, device)
    print(json.dumps(scores, indent=2))


if __name__ == "__main__":
    main()
