#!/usr/bin/env python
"""Launch ReVal / TBRM / GRPO training.

Examples
--------
# ReVal on DeepSeek-R1-Distill-1.5B (paper main setting)
python scripts/train.py --config configs/dpsk_r1_distill_1.5b.yaml

# GRPO baseline, same model
python scripts/train.py --config configs/dpsk_r1_distill_1.5b.yaml --set algorithm=grpo

# Offline smoke test (tiny random model, builtin arithmetic, no downloads)
python scripts/train.py --config configs/tiny_smoke.yaml
"""

from __future__ import annotations

import argparse
import ast

from reval.config import Config
from reval.trainer import Trainer


def _parse_value(v: str):
    """Parse an override value: try literal eval, fall back to string."""
    try:
        return ast.literal_eval(v)
    except (ValueError, SyntaxError):
        return v


def main():
    ap = argparse.ArgumentParser(description="Train ReVal / TBRM / GRPO.")
    ap.add_argument("--config", type=str, default=None, help="YAML/JSON config path")
    ap.add_argument(
        "--set", nargs="*", default=[], metavar="KEY=VALUE",
        help="override config fields, e.g. --set beta=0.02 algorithm=grpo",
    )
    args = ap.parse_args()

    cfg = Config.load(args.config) if args.config else Config()
    overrides = {}
    for item in args.set:
        if "=" not in item:
            raise SystemExit(f"bad --set entry (need KEY=VALUE): {item}")
        k, v = item.split("=", 1)
        overrides[k] = _parse_value(v)
    if overrides:
        cfg = cfg.merge_overrides(overrides)

    print("=== ReVal config ===")
    print(cfg.to_json())
    Trainer(cfg).train()


if __name__ == "__main__":
    main()
