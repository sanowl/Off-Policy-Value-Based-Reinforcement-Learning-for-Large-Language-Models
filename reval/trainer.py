"""ReVal trainer -- Algorithm 1.

Implements the off-policy value-based training loop::

    Initialize replay buffer D_replay = {}; reference pi_ref = pi_theta_0
    for t = 1..T:
        # line 3: collect rollouts from the current policy
        D^t = { sampled trajectories for each prompt in the batch }
        # line 4: FIFO buffer update
        D_replay <- D_replay U D^t   (evict oldest if over capacity)
        for k = 1..K:                # line 6, K updates per round
            D_batch ~ D_replay       # uniform off-policy minibatch
            theta <- theta - lr * grad L_ReVal(theta; D_batch)   (Eq. 2)
        # line 7: next prompt batch is drawn at the top of the loop

Periodically resets pi_ref <- pi_theta (Sec. 5.5.2). Setting ``algorithm="grpo"``
swaps in the on-policy GRPO baseline (no buffer reuse).
"""

from __future__ import annotations

import json
import os
import time
from typing import Dict, List

import torch

from . import losses as L
from .buffer import ReplayBuffer, Trajectory, collate
from .config import Config
from .data import load_dataset_examples
from .evaluate import evaluate_all
from .models import load_policy_and_reference, load_tokenizer, reset_reference, resolve_device
from .qfunc import gather_token_logprobs, trajectory_quantities
from .rollout import collect_trajectories


def _chunks(items: List, size: int):
    for i in range(0, len(items), size):
        yield items[i : i + size]


class Trainer:
    def __init__(self, cfg: Config):
        self.cfg = cfg
        self.device = resolve_device(cfg.device)
        self.tokenizer = load_tokenizer(cfg.model_name)
        self.policy, self.reference = load_policy_and_reference(
            cfg.model_name, cfg.dtype, self.device, cfg.attn_implementation
        )
        self.optimizer = torch.optim.AdamW(
            self.policy.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay
        )
        self.buffer = ReplayBuffer(cfg.buffer_capacity, seed=cfg.seed)
        self.examples = load_dataset_examples(
            cfg.train_source, cfg.train_split, cfg.train_limit, cfg.seed
        )
        self._prompt_cursor = 0
        self._group_counter = 0
        self.global_step = 0
        os.makedirs(cfg.output_dir, exist_ok=True)
        self._log_path = os.path.join(cfg.output_dir, f"{cfg.run_name}.jsonl")

    # ------------------------------------------------------------------ #
    # data helpers
    # ------------------------------------------------------------------ #
    def _next_prompts(self):
        cfg = self.cfg
        out = []
        for _ in range(cfg.num_prompts):
            out.append(self.examples[self._prompt_cursor % len(self.examples)])
            self._prompt_cursor += 1
        return out

    # ------------------------------------------------------------------ #
    # forward / loss for the ReVal family
    # ------------------------------------------------------------------ #
    def _policy_quantities(self, batch):
        out = self.policy(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"])
        return trajectory_quantities(
            out.logits.float(), batch["input_ids"], batch["response_mask"], batch["prompt_lens"]
        )

    @torch.no_grad()
    def _reference_quantities(self, batch):
        out = self.reference(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"])
        return trajectory_quantities(
            out.logits.float(), batch["input_ids"], batch["response_mask"], batch["prompt_lens"]
        )

    def _reval_update(self, trajs: List[Trajectory]) -> Dict[str, float]:
        """One gradient step on a Bellman-residual objective (Eq. 2 / TBRM / Eq. 8)."""
        cfg = self.cfg
        self.policy.train()
        self.optimizer.zero_grad(set_to_none=True)
        n_total = len(trajs)
        agg: Dict[str, float] = {}

        for chunk in _chunks(trajs, cfg.micro_batch_size):
            batch = collate(
                chunk, self.tokenizer.pad_token_id, self.device,
                max_len=cfg.max_prompt_len + cfg.max_new_tokens,
            )
            logp_theta, v1_theta = self._policy_quantities(batch)
            logp_ref, v1_ref = self._reference_quantities(batch)
            reward = L.transform_rewards(batch["rewards"], batch["group_ids"], cfg.reward_transform)

            loss, metrics = L.bellman_loss(
                logp_theta, v1_theta, logp_ref, v1_ref, reward, cfg.beta,
                objective=cfg.algorithm,
            )
            # scale so summed micro-batch grads == grad of the full-batch mean
            (loss * (len(chunk) / n_total)).backward()
            for k, v in metrics.items():
                agg[k] = agg.get(k, 0.0) + float(v) * (len(chunk) / n_total)

        grad_norm = torch.nn.utils.clip_grad_norm_(self.policy.parameters(), cfg.grad_clip)
        self.optimizer.step()
        agg["grad_norm"] = float(grad_norm)
        return agg

    # ------------------------------------------------------------------ #
    # GRPO baseline (on-policy)
    # ------------------------------------------------------------------ #
    def _grpo_update(self, trajs: List[Trajectory]) -> Dict[str, float]:
        cfg = self.cfg
        rewards = torch.tensor([t.reward for t in trajs], dtype=torch.float32, device=self.device)
        group_ids = torch.tensor([t.group_id for t in trajs], dtype=torch.long, device=self.device)
        advantages = L.grpo_advantages(rewards, group_ids)

        # behavior-policy (old) per-token log-probs, detached.
        old_logps = []
        self.policy.eval()
        with torch.no_grad():
            for chunk in _chunks(trajs, cfg.micro_batch_size):
                batch = collate(chunk, self.tokenizer.pad_token_id, self.device,
                                max_len=cfg.max_prompt_len + cfg.max_new_tokens)
                out = self.policy(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"])
                tlp = gather_token_logprobs(out.logits[:, :-1].float(), batch["input_ids"][:, 1:])
                old_logps.append((tlp.detach(), batch["response_mask"][:, 1:].clone()))

        agg: Dict[str, float] = {}
        self.policy.train()
        for _ in range(cfg.grpo_epochs):
            self.optimizer.zero_grad(set_to_none=True)
            n_total = len(trajs)
            for ci, chunk in enumerate(_chunks(trajs, cfg.micro_batch_size)):
                batch = collate(chunk, self.tokenizer.pad_token_id, self.device,
                                max_len=cfg.max_prompt_len + cfg.max_new_tokens)
                out = self.policy(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"])
                tlp = gather_token_logprobs(out.logits[:, :-1].float(), batch["input_ids"][:, 1:])
                old_tlp, rmask = old_logps[ci]
                idx = slice(ci * cfg.micro_batch_size, ci * cfg.micro_batch_size + len(chunk))
                loss, metrics = L.grpo_loss(
                    tlp, old_tlp, advantages[idx], rmask,
                    clip_low=cfg.grpo_clip_low, clip_high=cfg.grpo_clip_high,
                )
                (loss * (len(chunk) / n_total)).backward()
                for k, v in metrics.items():
                    agg[k] = agg.get(k, 0.0) + float(v) * (len(chunk) / n_total)
            grad_norm = torch.nn.utils.clip_grad_norm_(self.policy.parameters(), cfg.grad_clip)
            self.optimizer.step()
            agg["grad_norm"] = float(grad_norm)
        return agg

    # ------------------------------------------------------------------ #
    # main loop (Algorithm 1)
    # ------------------------------------------------------------------ #
    def train(self):
        cfg = self.cfg
        for t in range(1, cfg.total_iterations + 1):
            # line 3: collect rollouts under the current policy
            prompts = self._next_prompts()
            new_trajs = collect_trajectories(
                self.policy, self.tokenizer, prompts, cfg, self.device,
                group_offset=self._group_counter,
            )
            self._group_counter += len(prompts)

            if cfg.algorithm == "grpo":
                # on-policy: update directly on freshly collected data, no replay.
                metrics = self._grpo_update(new_trajs)
                self.global_step += 1
            else:
                # line 4: FIFO buffer update
                self.buffer.extend(new_trajs)
                # line 6: K off-policy updates from the replay buffer
                metrics = {}
                for _ in range(cfg.updates_per_round):
                    batch = self.buffer.sample(cfg.update_batch_size)
                    metrics = self._reval_update(batch)
                    self.global_step += 1
                    self._maybe_reset_reference()

            if cfg.algorithm == "grpo":
                self._maybe_reset_reference()

            self._log(t, new_trajs, metrics)
            if cfg.eval_every and t % cfg.eval_every == 0:
                self._run_eval(t)
            if cfg.save_every and t % cfg.save_every == 0:
                self.save(os.path.join(cfg.output_dir, f"step_{t}"))

    def _maybe_reset_reference(self):
        cfg = self.cfg
        if cfg.ref_reset_steps and self.global_step > 0 and self.global_step % cfg.ref_reset_steps == 0:
            reset_reference(self.reference, self.policy)

    # ------------------------------------------------------------------ #
    # logging / io / eval
    # ------------------------------------------------------------------ #
    def _log(self, iteration, trajs, metrics):
        if iteration % self.cfg.log_every != 0:
            return
        acc = sum(t.reward for t in trajs) / max(len(trajs), 1)
        record = {
            "iter": iteration,
            "step": self.global_step,
            "buffer": len(self.buffer),
            "rollout_acc": acc,
            **{k: round(v, 5) for k, v in metrics.items()},
        }
        line = json.dumps(record)
        with open(self._log_path, "a") as f:
            f.write(line + "\n")
        print(line, flush=True)

    def _run_eval(self, iteration):
        scores = evaluate_all(self.policy, self.tokenizer, self.cfg, self.device)
        if not scores:
            return
        record = {"iter": iteration, "step": self.global_step, "eval": scores}
        with open(self._log_path, "a") as f:
            f.write(json.dumps(record) + "\n")
        print("EVAL", json.dumps(scores), flush=True)

    def save(self, path):
        os.makedirs(path, exist_ok=True)
        self.policy.save_pretrained(path)
        self.tokenizer.save_pretrained(path)
        with open(os.path.join(path, "reval_config.json"), "w") as f:
            f.write(self.cfg.to_json())
        t0 = time.strftime("%Y-%m-%d %H:%M:%S")
        print(f"[{t0}] saved checkpoint -> {path}", flush=True)
