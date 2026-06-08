"""Trajectory collection (Algorithm 1, line 3).

For each prompt we sample ``N`` responses from the current policy ``pi_theta`` at
temperature 1.0, verify each with ``r_rule``, and package them as
:class:`~reval.buffer.Trajectory` objects to add to the replay buffer.

Two backends are provided:

* ``"hf"``  -- ``model.generate`` with sampling (default; no extra deps).
* ``"vllm"`` -- optional high-throughput batched generation if ``vllm`` is
  installed (matches the paper's Verl+vLLM setup; falls back with a clear error
  otherwise).
"""

from __future__ import annotations

from typing import List

import torch

from .buffer import Trajectory
from .data import Example, build_chat
from .rewards import math_reward


def render_prompt(tokenizer, example: Example, template: str) -> List[int]:
    """Render an example into prompt token ids via the chat template."""
    messages, assistant_prefix = build_chat(example.question, template)
    text = tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )
    if assistant_prefix:
        text = text + assistant_prefix
    return tokenizer(text, add_special_tokens=False)["input_ids"]


@torch.no_grad()
def generate_hf(
    model,
    tokenizer,
    prompt_ids_batch: List[List[int]],
    *,
    rollouts_per_prompt: int,
    max_new_tokens: int,
    temperature: float,
    top_p: float,
    device,
    max_prompt_len: int,
) -> List[List[List[int]]]:
    """Return, for each prompt, a list of ``N`` generated response-id lists."""
    model.eval()
    pad_id = tokenizer.pad_token_id
    results: List[List[List[int]]] = []
    for prompt_ids in prompt_ids_batch:
        prompt_ids = prompt_ids[:max_prompt_len]
        inp = torch.tensor([prompt_ids], device=device)
        attn = torch.ones_like(inp)
        out = model.generate(
            input_ids=inp,
            attention_mask=attn,
            do_sample=temperature > 0,
            temperature=temperature,
            top_p=top_p,
            max_new_tokens=max_new_tokens,
            num_return_sequences=rollouts_per_prompt,
            pad_token_id=pad_id,
        )
        plen = inp.shape[1]
        responses = []
        for seq in out:
            resp = seq[plen:].tolist()
            # strip trailing pad tokens
            while resp and resp[-1] == pad_id:
                resp.pop()
            responses.append(resp)
        results.append(responses)
    return results


def _generate_vllm(llm, tokenizer, prompt_token_texts, sampling_params):  # pragma: no cover
    outputs = llm.generate(prompt_token_ids=prompt_token_texts, sampling_params=sampling_params)
    return [[list(o.token_ids) for o in out.outputs] for out in outputs]


def collect_trajectories(
    model,
    tokenizer,
    examples: List[Example],
    cfg,
    device,
    *,
    group_offset: int = 0,
    vllm_engine=None,
) -> List[Trajectory]:
    """Sample rollouts for a list of examples and score them with ``r_rule``.

    Each example becomes a *group* of ``N`` trajectories sharing a ``group_id``
    (used for group-relative reward transforms / GRPO advantages).
    """
    prompt_ids_batch = [render_prompt(tokenizer, ex, cfg.prompt_template) for ex in examples]

    if cfg.rollout_backend == "vllm":  # pragma: no cover - optional path
        try:
            from vllm import SamplingParams
        except ImportError as e:
            raise ImportError("rollout_backend='vllm' requires the vllm package") from e
        sp = SamplingParams(
            n=cfg.rollouts_per_prompt,
            temperature=cfg.temperature,
            top_p=cfg.top_p,
            max_tokens=cfg.max_new_tokens,
        )
        responses_batch = _generate_vllm(vllm_engine, tokenizer, prompt_ids_batch, sp)
    else:
        responses_batch = generate_hf(
            model,
            tokenizer,
            prompt_ids_batch,
            rollouts_per_prompt=cfg.rollouts_per_prompt,
            max_new_tokens=cfg.max_new_tokens,
            temperature=cfg.temperature,
            top_p=cfg.top_p,
            device=device,
            max_prompt_len=cfg.max_prompt_len,
        )

    trajectories: List[Trajectory] = []
    for g, (ex, prompt_ids, responses) in enumerate(
        zip(examples, prompt_ids_batch, responses_batch)
    ):
        prompt_ids = prompt_ids[: cfg.max_prompt_len]
        for resp_ids in responses:
            text = tokenizer.decode(resp_ids, skip_special_tokens=True)
            reward = math_reward(text, ex.answer)
            trajectories.append(
                Trajectory(
                    prompt_ids=list(prompt_ids),
                    response_ids=list(resp_ids),
                    reward=reward,
                    group_id=group_offset + g,
                )
            )
    return trajectories
