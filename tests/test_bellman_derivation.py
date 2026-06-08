"""Faithfulness test: the closed-form ReVal residual (Eq. 2) equals the explicit
sum of per-step soft Bellman residuals it is derived from (Sec. 4.2).

We build a tiny synthetic MDP (small vocab, short sequence), evaluate the
per-step operator ``sum_h [ Q_theta - T_beta Q_theta ]`` by brute force, and
check it matches ``(V_theta(s1)-V_ref(s1)) + (logp_theta-logp_ref) - r/beta``.
"""

import torch

from reval.losses import reval_residual
from reval.qfunc import trajectory_quantities


def _bruteforce_step_sum(logits_theta, logits_ref, input_ids, prompt_len, H, reward, beta):
    """Explicit sum of per-step residuals Q_theta - (T_beta Q_theta)."""
    total = 0.0
    for h in range(1, H + 1):
        idx = prompt_len - 1 + (h - 1)            # logits row that predicts a_h
        a_h = input_ids[idx + 1].item()           # the chosen response token
        q_theta = logits_theta[idx, a_h]
        v_theta_next = torch.logsumexp(logits_theta[idx + 1], dim=-1) if h < H else logits_theta.new_tensor(0.0)
        v_ref_h = torch.logsumexp(logits_ref[idx], dim=-1)
        v_ref_next = torch.logsumexp(logits_ref[idx + 1], dim=-1) if h < H else logits_ref.new_tensor(0.0)
        logpi_ref = torch.log_softmax(logits_ref[idx], dim=-1)[a_h]
        r_h = (reward if h == H else 0.0) / beta
        target = r_h + logpi_ref + v_ref_h - v_ref_next + v_theta_next   # (T_beta Q)(s_h,a_h)
        total = total + (q_theta - target)
    return total


def test_closed_form_matches_per_step_bellman():
    torch.manual_seed(0)
    V, prompt_len, H = 7, 2, 3
    L = prompt_len + H
    beta, reward = 0.5, 1.0

    logits_theta = torch.randn(L, V, dtype=torch.float64)
    logits_ref = torch.randn(L, V, dtype=torch.float64)
    input_ids = torch.randint(0, V, (L,))

    brute = _bruteforce_step_sum(logits_theta, logits_ref, input_ids, prompt_len, H, reward, beta)

    # closed form via the same quantities the trainer computes
    ids = input_ids.unsqueeze(0)
    resp_mask = torch.zeros(1, L)
    resp_mask[0, prompt_len:] = 1
    plens = torch.tensor([prompt_len])
    logp_t, v1_t = trajectory_quantities(logits_theta.unsqueeze(0), ids, resp_mask, plens)
    logp_r, v1_r = trajectory_quantities(logits_ref.unsqueeze(0), ids, resp_mask, plens)
    closed = reval_residual(logp_t, v1_t, logp_r, v1_r, torch.tensor([reward]), beta)

    assert torch.allclose(brute, closed.squeeze().double(), atol=1e-8), (brute, closed)
