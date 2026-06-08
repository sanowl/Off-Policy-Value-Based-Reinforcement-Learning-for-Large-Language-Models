"""FIFO replay buffer for off-policy reuse (Sec. 4.3).

This is the data-side mechanism that makes ReVal off-policy. Each iteration
``B`` freshly collected trajectories are appended; the buffer holds the most
recent ``M`` (capacity), evicting oldest-first when full. Each gradient step
samples a batch of size ``B`` uniformly from the *whole* buffer.

A trajectory stays in the buffer for ``floor(M / B)`` iterations and is sampled
with probability ``B / M`` per update, so the expected number of gradient
updates it contributes to is (Eq. 3)::

    E[updates per trajectory] = floor(M / B) * (B / M) * K ~= K

The paper uses ``B = 1024``, ``M = 5120``, ``K = 2`` (expected reuse ~2x vs the
one-shot use of on-policy methods). A trajectory is stored as raw tokens + gold
answer + reward; all value/log-prob quantities are recomputed at update time,
which is required because the reference policy is periodically reset.
"""

from __future__ import annotations

import random
from collections import deque
from dataclasses import dataclass
from typing import List

import torch


@dataclass
class Trajectory:
    """A stored rollout. Token ids are CPU int lists to keep the buffer light."""

    prompt_ids: List[int]
    response_ids: List[int]
    reward: float
    group_id: int  # id of the source prompt (for group-relative stats)

    @property
    def prompt_len(self) -> int:
        return len(self.prompt_ids)

    @property
    def input_ids(self) -> List[int]:
        return self.prompt_ids + self.response_ids


class ReplayBuffer:
    """First-in-first-out replay buffer of fixed capacity ``M``."""

    def __init__(self, capacity: int, seed: int = 0):
        self.capacity = capacity
        self._buf: deque[Trajectory] = deque(maxlen=capacity)
        self._rng = random.Random(seed)

    def __len__(self) -> int:
        return len(self._buf)

    def add(self, traj: Trajectory) -> None:
        # deque(maxlen=...) evicts the oldest automatically -> FIFO eviction.
        self._buf.append(traj)

    def extend(self, trajs: List[Trajectory]) -> None:
        for t in trajs:
            self.add(t)

    def sample(self, batch_size: int) -> List[Trajectory]:
        """Uniformly sample ``batch_size`` trajectories (with replacement if the
        buffer is smaller than the requested batch)."""
        n = len(self._buf)
        if n == 0:
            return []
        if n >= batch_size:
            return self._rng.sample(list(self._buf), batch_size)
        return [self._rng.choice(self._buf) for _ in range(batch_size)]


def collate(
    trajs: List[Trajectory],
    pad_token_id: int,
    device: torch.device,
    max_len: int | None = None,
):
    """Left-prompt / right-pad a list of trajectories into model tensors.

    Returns a dict with:
      * ``input_ids``     ``[B, L]``
      * ``attention_mask````[B, L]`` (1 on real tokens)
      * ``response_mask`` ``[B, L]`` (1 on generated response tokens)
      * ``prompt_lens``   ``[B]``
      * ``rewards``       ``[B]`` float
      * ``group_ids``     ``[B]`` long
    """
    seqs = [t.input_ids for t in trajs]
    if max_len is not None:
        seqs = [s[:max_len] for s in seqs]
    L = max(len(s) for s in seqs)
    B = len(seqs)

    input_ids = torch.full((B, L), pad_token_id, dtype=torch.long)
    attention_mask = torch.zeros((B, L), dtype=torch.long)
    response_mask = torch.zeros((B, L), dtype=torch.long)
    prompt_lens = torch.zeros(B, dtype=torch.long)

    for i, t in enumerate(trajs):
        ids = t.input_ids
        if max_len is not None:
            ids = ids[:max_len]
        n = len(ids)
        pl = min(t.prompt_len, n)
        input_ids[i, :n] = torch.tensor(ids, dtype=torch.long)
        attention_mask[i, :n] = 1
        response_mask[i, pl:n] = 1
        prompt_lens[i] = pl

    return {
        "input_ids": input_ids.to(device),
        "attention_mask": attention_mask.to(device),
        "response_mask": response_mask.to(device),
        "prompt_lens": prompt_lens.to(device),
        "rewards": torch.tensor([t.reward for t in trajs], dtype=torch.float32, device=device),
        "group_ids": torch.tensor([t.group_id for t in trajs], dtype=torch.long, device=device),
    }
