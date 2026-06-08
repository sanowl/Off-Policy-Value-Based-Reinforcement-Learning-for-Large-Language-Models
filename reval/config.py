"""Experiment configuration.

A single :class:`Config` dataclass holds every knob, with defaults matching the
paper's Appendix A. Configs can be loaded from YAML (if ``pyyaml`` is present)
or JSON, and any field can be overridden from the command line.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field, fields
from typing import Any, Dict, List, Optional


@dataclass
class Config:
    # ---- objective / algorithm -------------------------------------------- #
    algorithm: str = "reval"          # "reval" | "tbrm" | "regression" | "grpo"
    beta: float = 0.002               # reward scaling (Sec. 5.5.3): 0.002 (1.5B), 0.02 (7B)
    reward_transform: str = "zero_one"  # "zero_one" | "pm_one" | "group_norm"

    # ---- model ------------------------------------------------------------ #
    model_name: str = "deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B"
    prompt_template: str = "dpsk"     # "dpsk" | "qwen"
    dtype: str = "bfloat16"
    attn_implementation: Optional[str] = None  # e.g. "flash_attention_2"
    device: str = "auto"              # "auto" | "cuda" | "mps" | "cpu"

    # ---- data ------------------------------------------------------------- #
    train_source: str = "agentica-org/DeepScaleR-Preview-Dataset"
    train_split: str = "train"
    train_limit: Optional[int] = None
    seed: int = 0

    # ---- generation / rollout --------------------------------------------- #
    num_prompts: int = 128            # M = 128 prompts per generation round
    rollouts_per_prompt: int = 8      # N = 8 rollouts; set 1 for the limited-rollout regime
    temperature: float = 1.0
    top_p: float = 1.0
    max_prompt_len: int = 1024
    max_new_tokens: int = 8192        # 8K context (Appendix A)
    rollout_backend: str = "hf"       # "hf" | "vllm"

    # ---- replay buffer (Sec. 4.3) ----------------------------------------- #
    buffer_capacity: int = 5120       # M
    updates_per_round: int = 2        # K (data reuse factor); =step in Fig. 3
    update_batch_size: int = 1024     # B (trajectories per gradient step)

    # ---- optimization ----------------------------------------------------- #
    lr: float = 1e-6                  # Appendix A
    weight_decay: float = 0.0
    grad_clip: float = 1.0
    micro_batch_size: int = 8         # forward/backward chunk (gradient accumulation)
    total_iterations: int = 650       # T (Sec. 5.1)

    # ---- reference policy (Sec. 5.5.2) ------------------------------------ #
    ref_reset_steps: Optional[int] = 200  # reset pi_ref -> pi_theta every N steps; None disables

    # ---- GRPO baseline ---------------------------------------------------- #
    grpo_clip_low: float = 0.2        # Appendix A
    grpo_clip_high: float = 0.28
    grpo_epochs: int = 1              # PPO inner epochs over the on-policy batch

    # ---- evaluation ------------------------------------------------------- #
    eval_every: int = 10              # iterations (Appendix A)
    eval_samples_per_prompt: int = 16  # avg@16
    eval_cap: int = 100               # sub-sample large benchmarks to <=100 prompts
    eval_benchmarks: List[str] = field(
        default_factory=lambda: ["aime", "aime25", "amc", "math", "minerva", "olympiad", "gpqa"]
    )
    eval_sources: Dict[str, str] = field(default_factory=dict)  # benchmark -> jsonl/hf id

    # ---- logging / io ----------------------------------------------------- #
    output_dir: str = "outputs/reval"
    log_every: int = 1
    save_every: Optional[int] = 100
    run_name: str = "reval"

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "Config":
        known = {f.name for f in fields(cls)}
        unknown = set(d) - known
        if unknown:
            raise ValueError(f"unknown config keys: {sorted(unknown)}")
        return cls(**d)

    @classmethod
    def load(cls, path: str) -> "Config":
        with open(path) as f:
            text = f.read()
        if path.endswith((".yaml", ".yml")):
            try:
                import yaml  # type: ignore

                d = yaml.safe_load(text)
            except ImportError as e:  # pragma: no cover
                raise ImportError("pyyaml required to load YAML configs; `pip install pyyaml`") from e
        else:
            d = json.loads(text)
        return cls.from_dict(d or {})

    def merge_overrides(self, overrides: Dict[str, Any]) -> "Config":
        d = asdict(self)
        for k, v in overrides.items():
            if k not in d:
                raise ValueError(f"unknown override: {k}")
            d[k] = v
        return Config.from_dict(d)

    def to_json(self) -> str:
        return json.dumps(asdict(self), indent=2)
