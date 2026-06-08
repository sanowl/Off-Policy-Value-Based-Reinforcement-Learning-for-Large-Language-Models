"""Training objectives.

Central object is the **ReVal trajectory-level Bellman residual** (Eq. 2). It is
derived by summing the reward-shaped soft Bellman operator (Sec. 4.2)

    (T_beta Q)(s_h,a_h) = r_rule(s_h,a_h)/beta + log pi_ref(a_h|s_h)
                          + V_ref(s_h) - V_ref(s_{h+1})        # reward shaping
                          + E_{s_{h+1}}[ log sum_a exp Q(s_{h+1},a) ]

over h = 1..H. The telescoping ``V_ref`` shaping term and the logit-as-Q identity
``log pi_theta(tau) = sum_h Q_theta(s_h,a_h) - sum_h V_theta(s_h)`` collapse the
per-step residual ``sum_h [ Q_theta - T_beta Q_theta ]`` into a single
trajectory-level scalar::

    residual(tau) = ( V_theta(s_1) - V_ref(s_1) )
                  + ( log pi_theta(tau) - log pi_ref(tau) )
                  - r_rule(tau) / beta
    L_ReVal(theta) = mean_tau residual(tau)^2                  # Eq. 2

The shaping term ``V_ref(s_1)`` is exactly what gives ReVal **Calibrated
Initialization** (Prop. 2): with ``pi_theta = pi_ref`` and ``r = 0`` every term
cancels and ``L_ReVal = 0`` -- so a reward-free start produces no spurious policy
drift. Dropping ``V_ref(s_1)`` recovers **TBRM**, which leaves a residual
``V_theta(s_1)`` and therefore violates the property (Prop. 1).
"""

from __future__ import annotations

import torch


# --------------------------------------------------------------------------- #
# Reward transforms (Sec. 5.5.4, "The Utilization of Negative Samples")
# --------------------------------------------------------------------------- #
def transform_rewards(rewards: torch.Tensor, group_ids: torch.Tensor, mode: str) -> torch.Tensor:
    """Map raw verifiable rewards into the reward signal used by the loss.

    Args:
        rewards: ``[B]`` raw 0/1 verifiable rewards.
        group_ids: ``[B]`` prompt id each trajectory belongs to (for group stats).
        mode: one of
            * ``"zero_one"``  -- r in {0, 1} (default; the bare verifiable reward).
            * ``"pm_one"``    -- +1 correct / -1 incorrect (degrades, per Fig. 9).
            * ``"group_norm"``-- ``r - mean_group(r)``, the GRPO-style centered
              advantage that best exploits negative samples (Fig. 9). No std
              division is used, matching the paper's "normalized advantage".
    """
    if mode == "zero_one":
        return rewards
    if mode == "pm_one":
        return rewards * 2.0 - 1.0
    if mode == "group_norm":
        out = rewards.clone()
        for g in torch.unique(group_ids):
            m = group_ids == g
            out[m] = rewards[m] - rewards[m].mean()
        return out
    raise ValueError(f"unknown reward transform: {mode}")


# --------------------------------------------------------------------------- #
# ReVal family residuals
# --------------------------------------------------------------------------- #
def reval_residual(logp_theta, v1_theta, logp_ref, v1_ref, reward, beta):
    """Eq. 2 residual (per-trajectory)."""
    return (v1_theta - v1_ref) + (logp_theta - logp_ref) - reward / beta


def tbrm_residual(logp_theta, v1_theta, logp_ref, reward, beta):
    """TBRM residual (Sec. 4.1): ReVal without the ``V_ref(s_1)`` shaping term."""
    return v1_theta + (logp_theta - logp_ref) - reward / beta


def regression_residual(logp_theta, logp_ref, reward, beta):
    """Eq. 8 variant: drop ``V_theta(s_1)`` entirely (KL-regression form)."""
    return (logp_theta - logp_ref) - reward / beta


def bellman_loss(
    logp_theta,
    v1_theta,
    logp_ref,
    v1_ref,
    reward,
    beta,
    *,
    objective: str = "reval",
):
    """Mean-squared trajectory Bellman residual for the ReVal family.

    Args:
        objective: ``"reval"`` (Eq. 2), ``"tbrm"``, or ``"regression"`` (Eq. 8).

    Returns:
        ``(loss, metrics)`` where ``metrics`` holds detached diagnostics
        (residual mean/abs, value gap, log-ratio) used by the gradient-dynamics
        analysis in Sec. 5.5.1.
    """
    if objective == "reval":
        res = reval_residual(logp_theta, v1_theta, logp_ref, v1_ref, reward, beta)
    elif objective == "tbrm":
        res = tbrm_residual(logp_theta, v1_theta, logp_ref, reward, beta)
    elif objective == "regression":
        res = regression_residual(logp_theta, logp_ref, reward, beta)
    else:
        raise ValueError(f"unknown objective: {objective}")

    loss = (res ** 2).mean()
    with torch.no_grad():
        log_ratio = logp_theta - logp_ref  # approx token-summed log pi_theta/pi_ref
        metrics = {
            "loss": loss.detach(),
            "residual_mean": res.mean(),
            "residual_abs": res.abs().mean(),
            "value_gap": (v1_theta - v1_ref).mean(),
            "seq_log_ratio": log_ratio.mean(),
            "reward_mean": reward.float().mean(),
        }
    return loss, metrics


# --------------------------------------------------------------------------- #
# GRPO baseline (Shao et al., 2024) -- on-policy, no value/critic
# --------------------------------------------------------------------------- #
def grpo_advantages(rewards: torch.Tensor, group_ids: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """Group-relative advantage ``(r - mean_g) / (std_g + eps)`` per trajectory."""
    adv = torch.zeros_like(rewards, dtype=torch.float32)
    for g in torch.unique(group_ids):
        m = group_ids == g
        r = rewards[m].float()
        adv[m] = (r - r.mean()) / (r.std(unbiased=False) + eps)
    return adv


def grpo_loss(
    token_logp: torch.Tensor,
    old_token_logp: torch.Tensor,
    advantages: torch.Tensor,
    response_mask: torch.Tensor,
    *,
    clip_low: float = 0.2,
    clip_high: float = 0.28,
):
    """Token-level PPO-clipped GRPO loss with the paper's asymmetric clipping.

    Appendix A sets the importance-sampling clip thresholds asymmetrically to
    0.28 (upper) / 0.2 (lower) to absorb the vLLM/FSDP probability mismatch.

    Args:
        token_logp:     ``[B, T]`` current-policy per-token log-probs (response positions).
        old_token_logp: ``[B, T]`` behavior-policy per-token log-probs (detached).
        advantages:     ``[B]`` group-relative advantage, broadcast over tokens.
        response_mask:  ``[B, T]`` 1 on response tokens.
    """
    mask = response_mask.to(token_logp.dtype)
    ratio = torch.exp(token_logp - old_token_logp)
    adv = advantages.unsqueeze(-1)
    unclipped = ratio * adv
    clipped = torch.clamp(ratio, 1.0 - clip_low, 1.0 + clip_high) * adv
    per_tok = -torch.min(unclipped, clipped)
    loss = (per_tok * mask).sum() / mask.sum().clamp(min=1.0)
    with torch.no_grad():
        clipfrac = (((ratio < 1 - clip_low) | (ratio > 1 + clip_high)).to(mask.dtype) * mask).sum() / mask.sum().clamp(min=1.0)
        metrics = {
            "loss": loss.detach(),
            "ratio_mean": (ratio * mask).sum() / mask.sum().clamp(min=1.0),
            "clipfrac": clipfrac,
            "adv_mean": advantages.mean(),
        }
    return loss, metrics
