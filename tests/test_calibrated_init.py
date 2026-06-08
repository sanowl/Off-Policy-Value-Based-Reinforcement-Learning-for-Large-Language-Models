"""Calibrated Initialization (Definition 1) -- the paper's core theoretical claim.

Prop. 2: ReVal *satisfies* it -- with ``pi_theta = pi_ref`` and ``r = 0`` the
residual is exactly 0, so a reward-free start produces no policy drift.

Prop. 1: TBRM *violates* it -- setting ``r = 0`` leaves a residual ``V_theta(s1)``
that is generically nonzero, driving spurious updates (Appendix C).
"""

import torch

from reval.losses import bellman_loss, reval_residual, tbrm_residual
from reval.qfunc import trajectory_quantities


def _equal_policy_quantities():
    """Logits with pi_theta == pi_ref (identical logits)."""
    torch.manual_seed(1)
    B, L, V, prompt_len = 4, 6, 11, 2
    logits = torch.randn(B, L, V, dtype=torch.float64)
    ids = torch.randint(0, V, (B, L))
    resp_mask = torch.zeros(B, L)
    resp_mask[:, prompt_len:] = 1
    plens = torch.full((B,), prompt_len)
    logp, v1 = trajectory_quantities(logits, ids, resp_mask, plens)
    return logp, v1


def test_reval_satisfies_calibrated_init():
    logp, v1 = _equal_policy_quantities()
    reward = torch.zeros(logp.shape[0], dtype=torch.float64)
    res = reval_residual(logp, v1, logp.clone(), v1.clone(), reward, beta=0.01)
    assert torch.allclose(res, torch.zeros_like(res), atol=1e-9)

    loss, _ = bellman_loss(logp, v1, logp.clone(), v1.clone(), reward, 0.01, objective="reval")
    assert loss.item() < 1e-12


def test_tbrm_violates_calibrated_init():
    logp, v1 = _equal_policy_quantities()
    reward = torch.zeros(logp.shape[0], dtype=torch.float64)
    res = tbrm_residual(logp, v1, logp.clone(), reward, beta=0.01)
    # residual reduces to V_theta(s1), which is generically nonzero
    assert torch.allclose(res, v1)
    assert res.abs().max() > 1e-3
