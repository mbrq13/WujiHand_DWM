"""Experimental estimator primitives, never enabled by the crawl baseline."""

import torch


@torch.no_grad()
def support_projector(jacobian, ridge):
    """Regularized row space of the pre-action load-share Jacobian [..., tips, actions]."""
    if ridge <= 0:
        raise ValueError("positive ridge required")
    eye = torch.eye(jacobian.shape[-2], device=jacobian.device, dtype=jacobian.dtype)
    gram = jacobian @ jacobian.mT
    return jacobian.mT @ torch.linalg.solve(gram + ridge * eye, jacobian)


@torch.no_grad()
def corrected_mean_gradient(
    innovation, sigma, advantage, surrogate, derivative, projector, weights
):
    """Per-sample ascent direction for the conditional mean of a raw isotropic Gaussian.

    innovation is standardized. Both values are relative to action-independent
    baselines. derivative is d surrogate / d raw action. The matrix and weights
    must be fixed before drawing this innovation. Apply the policy VJP separately.
    """
    if sigma <= 0:
        raise ValueError("positive conditional standard deviation required")
    score = innovation / sigma
    zero_mean = derivative - score * surrogate[..., None]
    load = (projector @ zero_mean.unsqueeze(-1)).squeeze(-1)
    return score * advantage[..., None] + weights[0] * load + weights[1] * (zero_mean - load)
