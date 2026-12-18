"""ITOC with an initial adjoint pass and cached drift derivatives."""

import torch
from tqdm import trange

from .inversion import invert


def itoc(sampler, source, gradient, *, iterations, weight, lr, depth):
    indices, trajectory = invert(sampler, source, depth)
    controls = torch.zeros_like(torch.stack(trajectory[1:]), requires_grad=True)
    optimizer = torch.optim.Adam([controls], lr=lr)
    decay = sampler.itoc_decay
    schedule = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda k: max(decay**k, 0.5))
    cache = None

    for _ in trange(iterations, desc="ITOC"):
        adjoint = -weight * gradient(trajectory[-1])
        targets = torch.empty_like(controls)
        for k in reversed(range(len(indices))):
            i = indices[k]
            if cache is None:
                state = trajectory[k].detach().requires_grad_()
                previous, _ = sampler.step(state, i)
                (change,) = torch.autograd.grad(previous - state, state, adjoint)
            else:
                change = cache[k] * adjoint
            adjoint = adjoint + change
            targets[k] = -sampler.dt[i] * adjoint

        if not torch.isfinite(targets).all():
            raise FloatingPointError("ITOC produced a non-finite control target.")
        optimizer.zero_grad(set_to_none=True)
        (controls - targets).square().mean().backward()
        optimizer.step()
        schedule.step()

        # Cache the drift VJP against ones during the controlled rollout.
        trajectory, cache = [trajectory[0]], []
        for k, i in enumerate(indices):
            state = trajectory[-1].detach().requires_grad_()
            previous, _ = sampler.step(state, i)
            (derivative,) = torch.autograd.grad((previous - state).sum(), state)
            cache.append(derivative)
            trajectory.append((previous + controls[k]).detach())
    return trajectory[-1]
