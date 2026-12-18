from tqdm import trange


def ga(sampler, source, gradient, *, iterations, lr):
    """Gradient ascent directly in the VAE latent space."""
    x = source
    for _ in trange(iterations, desc="GA"):
        x = x + lr * gradient(x)
    return x
