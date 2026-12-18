import torch
from tqdm import tqdm


@torch.no_grad()
def invert(sampler, source, depth):
    """Return the active step indices and the trajectory from noisy to clean."""
    start = sampler.steps - int(depth * sampler.steps)
    indices = range(start, sampler.steps)
    trajectory = [source]
    for i in tqdm(reversed(indices), total=len(indices), desc="Inversion"):
        trajectory.append(sampler.invert(trajectory[-1], i))
    return indices, trajectory[::-1]
