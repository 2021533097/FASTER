from tqdm import tqdm

from .inversion import invert


def mpgd(sampler, source, gradient, *, depth, strength):
    indices, trajectory = invert(sampler, source, depth)
    x = trajectory[0]
    for i in tqdm(indices, desc="MPGD"):
        previous, clean = sampler.step(x, i)
        # The clean endpoint step is scaled to cancel its reverse-step coefficient.
        x = previous + strength * gradient(clean)
    return x
