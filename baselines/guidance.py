"""Inversion followed by DPS, FreeDoM or TFG guidance."""

import torch
from tqdm import tqdm

from .inversion import invert


def _clip(grad, limit):
    if limit is None:
        return grad
    norm = torch.linalg.vector_norm(grad, dim=(1, 2, 3), keepdim=True)
    return grad * (limit / norm.clamp_min(limit))


def _guide(sampler, source, gradient, depth, rho, *, name, repeats=1, inner=0, mu=0, sigma=0, clip=None):
    indices, trajectory = invert(sampler, source, depth)
    x = trajectory[0]
    for i in tqdm(indices, desc=name):
        scale = sampler.guidance[i]
        for repeat in range(repeats):
            eps = sigma * torch.randn_like(x) if sigma else 0
            # Backpropagate the reward gradient through the clean latent prediction.
            state = x.detach().requires_grad_()
            previous, clean = sampler.step(state, i)
            (grad,) = torch.autograd.grad(clean, state, gradient(clean.detach() + eps))
            grad = _clip(grad, clip)
            clean = clean.detach()
            updated = clean
            for _ in range(inner):
                updated = updated + mu * scale * _clip(gradient(updated + eps), clip)
            x = previous.detach() + sampler.correction(i, rho * scale * grad, updated - clean)
            if repeat + 1 < repeats:
                x = sampler.renoise(x, i)
    return x


def dps(sampler, source, gradient, *, depth, rho):
    return _guide(sampler, source, gradient, depth, rho, name="DPS")


def freedom(sampler, source, gradient, *, depth, rho):
    return _guide(sampler, source, gradient, depth, rho, name="FreeDoM", repeats=2)


def tfg(sampler, source, gradient, *, depth, rho, mu, sigma):
    return _guide(sampler, source, gradient, depth, rho, name="TFG", inner=4, mu=mu, sigma=sigma, clip=1.0)
