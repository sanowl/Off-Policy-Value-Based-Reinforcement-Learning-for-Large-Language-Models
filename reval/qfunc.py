"""Logit-as-Q parameterization (Sec. 4.1).

A language model trained by next-token prediction implicitly learns a soft
Q-function: with ``pi(.|s_h) = softmax(f(s_h, .))``, the logits ``f(s_h, a_h)``
*are* the soft Q-values of the data-generating policy (Li et al., 2025a). TBRM
(Yuan et al., 2025) and ReVal adopt this directly::

    Q_theta(s_h, a_h) := logit_theta(s_h, a_h)

so policy and value share a single model with no separate value network.

From this parameterization two trajectory-level quantities are all we need to
form the ReVal / TBRM Bellman residuals:

* ``log pi_theta(tau) = sum_h [ Q_theta(s_h, a_h) - V_theta(s_h) ]``
  the sequence log-probability of the response, where
  ``V_theta(s_h) = log sum_a exp Q_theta(s_h, a)`` is the induced soft value.
* ``V_theta(s_1) = log sum_a exp Q_theta(s_1, a)`` the value of the *first*
  state (the prompt), i.e. the log-partition of the logits that predict the
  first response token.

Because ``log pi_theta(a_h|s_h) = Q_theta(s_h,a_h) - V_theta(s_h)`` is exactly
the log-softmax of the logits, ``log pi_theta(tau)`` is just the usual summed
token log-probability. The only extra piece beyond a standard policy-gradient
codebase is ``V_theta(s_1)``.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F


def gather_token_logprobs(logits: torch.Tensor, target_ids: torch.Tensor) -> torch.Tensor:
    """Per-position log pi(target | context).

    Args:
        logits: ``[B, T, V]`` raw logits (Q-values).
        target_ids: ``[B, T]`` the token whose log-prob we read off.

    Returns:
        ``[B, T]`` log-softmax value at the target token.
    """
    logp = F.log_softmax(logits, dim=-1)
    return torch.gather(logp, dim=-1, index=target_ids.unsqueeze(-1)).squeeze(-1)


def trajectory_quantities(
    logits: torch.Tensor,
    input_ids: torch.Tensor,
    response_mask: torch.Tensor,
    prompt_lens: torch.Tensor,
):
    """Compute ``log pi(tau)`` and ``V(s_1)`` for a batch of full sequences.

    The "full sequence" for trajectory ``i`` is ``concat(prompt_i, response_i)``
    laid out left-aligned in ``input_ids`` (prompt first, then response, then
    padding). ``response_mask[i, j] == 1`` iff position ``j`` is a generated
    response token ``a_h`` of trajectory ``i``.

    Args:
        logits: ``[B, L, V]`` logits over the full sequence (Q-values at every
            state). ``logits[i, t]`` are the Q-values at state ``s = input_ids[i, :t+1]``
            and predict ``input_ids[i, t+1]``.
        input_ids: ``[B, L]``.
        response_mask: ``[B, L]`` 1 on response-token positions, 0 elsewhere
            (prompt + padding).
        prompt_lens: ``[B]`` number of prompt tokens; the first response token
            sits at index ``prompt_lens[i]``.

    Returns:
        ``(logp_tau, v1)`` each ``[B]``:
          * ``logp_tau`` = ``sum_h log pi_theta(a_h | s_h)``
          * ``v1`` = ``V_theta(s_1) = logsumexp_a logits[i, prompt_lens[i]-1, a]``
            (the logits that *predict* the first response token).
    """
    # Next-token alignment: logits[:, :-1] predict input_ids[:, 1:].
    shift_logits = logits[:, :-1, :]
    shift_targets = input_ids[:, 1:]
    # A response token at full-sequence index j (>=1) is target index j-1.
    shift_mask = response_mask[:, 1:].to(logits.dtype)

    token_logp = gather_token_logprobs(shift_logits, shift_targets)  # [B, L-1]
    logp_tau = (token_logp * shift_mask).sum(dim=-1)  # [B]

    # V(s_1): logsumexp of the logit row that predicts the first response token,
    # which lives at position prompt_lens[i] - 1 in the *unshifted* logits.
    batch_idx = torch.arange(logits.size(0), device=logits.device)
    first_state_idx = (prompt_lens - 1).clamp(min=0)
    v1_rows = logits[batch_idx, first_state_idx, :]  # [B, V]
    v1 = torch.logsumexp(v1_rows, dim=-1)  # [B]
    return logp_tau, v1


@torch.no_grad()
def reference_quantities(ref_model, input_ids, attention_mask, response_mask, prompt_lens):
    """``log pi_ref(tau)`` and ``V_ref(s_1)`` from the (frozen) reference model.

    These enter the ReVal residual as constants w.r.t. theta. They are recomputed
    on demand rather than cached, because the reference policy is periodically
    reset to the current policy (Sec. 5.5.2), which changes their values.
    """
    out = ref_model(input_ids=input_ids, attention_mask=attention_mask)
    return trajectory_quantities(out.logits.float(), input_ids, response_mask, prompt_lens)
