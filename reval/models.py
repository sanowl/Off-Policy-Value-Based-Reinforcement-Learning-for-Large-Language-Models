"""Model + tokenizer loading and reference-policy management.

ReVal is a *single-model* method: the same network provides both the policy
(``softmax`` over logits) and the value (``logsumexp`` over logits). We therefore
load one trainable policy and one frozen reference copy. The reference is reset
to the policy periodically during training (Sec. 5.5.2) by copying weights.
"""

from __future__ import annotations

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

_DTYPES = {
    "float32": torch.float32,
    "float16": torch.float16,
    "bfloat16": torch.bfloat16,
}


def resolve_device(device: str) -> torch.device:
    if device != "auto":
        return torch.device(device)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def load_tokenizer(model_name: str):
    tok = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    return tok


def load_model(model_name: str, dtype: str, device: torch.device, attn_implementation=None):
    kwargs = dict(torch_dtype=_DTYPES[dtype], trust_remote_code=True)
    if attn_implementation:
        kwargs["attn_implementation"] = attn_implementation
    model = AutoModelForCausalLM.from_pretrained(model_name, **kwargs)
    model.to(device)
    return model


def load_policy_and_reference(model_name, dtype, device, attn_implementation=None):
    """Load a trainable policy and a frozen reference initialized from the same
    checkpoint. ``theta_ref = theta_0`` at start (so the KL term is 0)."""
    policy = load_model(model_name, dtype, device, attn_implementation)
    reference = load_model(model_name, dtype, device, attn_implementation)
    reference.load_state_dict(policy.state_dict())
    freeze(reference)
    return policy, reference


def freeze(model) -> None:
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)


@torch.no_grad()
def reset_reference(reference, policy) -> None:
    """Reset ``pi_ref <- pi_theta`` (Sec. 5.5.2): relaxes the accumulated KL and
    restores the gradient magnitude (Eq. 4-5 dynamics)."""
    reference.load_state_dict(policy.state_dict())
    freeze(reference)
