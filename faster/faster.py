"""Fast Adjoint Stochastic Transport for Endpoint Refinement."""

import math

import torch
from tqdm import trange

from .network import DriftNet


@torch.no_grad()
def rollout(field, tau, steps, rng):
    """Euler-Maruyama simulation in displacement coordinates."""
    z = torch.zeros_like(field.source)
    noise = torch.randn(steps, *z.shape, device=z.device, generator=rng)
    h = 1.0 / steps
    times = torch.arange(steps, device=z.device, dtype=z.dtype).mul_(h)
    for t, eps in zip(times, noise):
        z.add_(field(z, t), alpha=h).add_(eps, alpha=tau * math.sqrt(h))
    return z


def prior_gradient(sampler, y, rng):
    """Retry a non-finite FP16 prediction with the same time and noise in FP32."""
    state = rng.get_state()
    grad = sampler.prior(y, rng)
    if torch.isfinite(grad).all():
        return grad
    rng.set_state(state)
    try:
        sampler.denoiser.float()
        return sampler.prior(y, rng)
    finally:
        sampler.denoiser.half()


def faster(
    sampler, source, gradient, *, iterations, steps, tau, alpha_tau2, c_r, c_p, seed, c_e=0, window=None
):
    device = source.device
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed)
        field = DriftNet(source).to(device)
    optimizer = torch.optim.Adam(
        [
            {"params": [field.mean], "lr": 0.02},
            {"params": field.net.parameters(), "lr": 0.001},
        ],
        capturable=device.type == "cuda",
    )
    # Keep the controller, prior and editing draws independent.
    rng = torch.Generator(device=device).manual_seed(seed)
    prior_rng = torch.Generator(device=device).manual_seed(seed + 3000 if c_e else seed)
    edit_rng = torch.Generator(device=device).manual_seed(seed + 2000)
    for _ in trange(iterations, desc="FASTER"):
        z = rollout(field, tau, steps, rng)
        with torch.no_grad():
            y = source + z
            target = (1 - alpha_tau2) * z
            if c_p:
                target -= c_p * prior_gradient(sampler, y, prior_rng)
            if c_r:
                target += c_r * gradient(y)
            if c_e:
                target += c_e * sampler.edit_gradient(y, window, edit_rng)
            if not torch.isfinite(target).all():
                continue

        # Both RAM updates use the latest endpoint and four independent bridges.
        for _ in range(2):
            t = torch.rand(4, 1, 1, 1, device=device, generator=rng)
            eps = torch.randn(4, *z.shape[1:], device=device, generator=rng)
            bridge = t * z + (t * (tau * tau) * (1 - t)).sqrt() * eps
            loss = 0.5 * (field(bridge, t) - target).square().mean()
            torch._assert_async(torch.isfinite(loss), "Non-finite RAM loss")
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()

    # Editing checkpoints use the same Brownian path at every iteration count.
    if c_e:
        rng = torch.Generator(device=device).manual_seed(seed + 5000)
    return source + rollout(field, tau, steps, rng)
