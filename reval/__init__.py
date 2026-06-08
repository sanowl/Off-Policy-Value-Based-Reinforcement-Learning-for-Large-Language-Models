"""ReVal: Off-Policy Value-Based Reinforcement Learning for LLMs.

A single-model, value-based RL framework that interprets LLM logits as soft
Q-values (logit-as-Q), trains a reward-shaped trajectory-level Bellman residual
(Eq. 2) satisfying Calibrated Initialization, and reuses experience through a
FIFO replay buffer for off-policy learning.

Reference implementation of "Off-Policy Value-Based Reinforcement Learning for
Large Language Models" (Wang et al., 2026), arXiv:2603.23355.
"""

from .config import Config

__all__ = ["Config"]
__version__ = "0.1.0"
