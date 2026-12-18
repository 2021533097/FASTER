"""Flow matching for Stable Diffusion 3 Medium."""

import torch
from accelerate import cpu_offload
from diffusers import StableDiffusion3Pipeline


class SD3:
    repo = "stabilityai/stable-diffusion-3-medium-diffusers"
    size = 768
    steps = 28
    itoc_decay = 0.9

    @torch.no_grad()
    def __init__(self, path, prompts, method, **options):
        pipe = StableDiffusion3Pipeline.from_pretrained(path, vae=None, torch_dtype=torch.float16, **options)
        if method == "faster":
            # Run each encoder on GPU, staging its weights one layer at a time.
            for encoder in (pipe.text_encoder, pipe.text_encoder_2, pipe.text_encoder_3):
                cpu_offload(encoder, execution_device=torch.device("cuda", torch.cuda.current_device()))
            pairs = [
                pipe.encode_prompt(p, None, None, device="cuda", max_sequence_length=77) for p in prompts
            ]
            text = torch.cat([pair[0] for pair in pairs])
            pooled = torch.cat([pair[2] for pair in pairs])
        else:
            text, _, pooled, _ = pipe.encode_prompt(
                prompts, None, None, device="cpu", do_classifier_free_guidance=False, max_sequence_length=77
            )
        dtype = torch.float32 if method == "itoc" else torch.float16
        self.text = text.to("cuda", dtype)
        self.pooled = pooled.to("cuda", dtype)
        self.denoiser = pipe.transformer.eval().requires_grad_(False).to("cuda", dtype)
        self.train_steps = pipe.scheduler.config.num_train_timesteps
        if method == "faster":
            return
        pipe.scheduler.set_timesteps(self.steps)
        self.times = pipe.scheduler.sigmas.cuda()
        self.dt = self.times[:-1] - self.times[1:]
        ratio = (1 - self.times[:-1]) / (1 - self.times[1:])
        self.guidance = ratio / ratio.mean()

    def predict(self, x, t):
        return self.denoiser(
            hidden_states=x.to(self.denoiser.dtype),
            timestep=(1000 * t).expand(len(x)),
            encoder_hidden_states=self.text.expand(len(x), -1, -1),
            pooled_projections=self.pooled.expand(len(x), -1),
        ).sample.float()

    @torch.no_grad()
    def invert(self, x, i):
        return x + self.dt[i] * self.predict(x, self.times[i + 1])

    def step(self, x, i):
        velocity = self.predict(x, self.times[i])
        return x - self.dt[i] * velocity, x - self.times[i] * velocity

    def correction(self, i, delta, clean_delta):
        return delta + (1 - self.times[i + 1]) * clean_delta

    def renoise(self, x, i):
        s = self.times[i + 1]
        dt = self.dt[i]
        return x - dt * x / (1 - s) + (2 * s * dt / (1 - s)).sqrt() * torch.randn_like(x)

    @torch.inference_mode()
    def _flow(self, y, window, rng):
        lo, hi = window
        t = lo + (hi - lo) * torch.rand(1, device=y.device, generator=rng)
        eps = torch.randn(y.shape, device=y.device, generator=rng)
        noise = torch.cat((eps, -eps))
        x = (1 - t) * y + t * noise
        dtype = self.denoiser.dtype
        text, pooled = self.text.to(dtype), self.pooled.to(dtype)
        if len(text) == 1:
            # Preserve the prior's broadcast layout for FP16 inference.
            batch = x
            text = text.expand(len(x), -1, -1)
            pooled = pooled.expand(len(x), -1)
        else:
            # Both edit prompts see the same pair of noisy latents.
            batch = torch.cat((x, x))
            text = text.repeat_interleave(len(x), dim=0)
            pooled = pooled.repeat_interleave(len(x), dim=0)
        velocity = self.denoiser(
            hidden_states=batch.to(dtype),
            timestep=t.expand(len(batch)).to(dtype) * self.train_steps,
            encoder_hidden_states=text,
            pooled_projections=pooled,
            return_dict=False,
        )[0].float()
        return t, x, noise, velocity

    def prior(self, y, rng):
        t, x, noise, velocity = self._flow(y, (0.1, 0.4), rng)
        return ((1 - t) / t * ((1 - t) * velocity + x - noise)).mean(0, keepdim=True)

    def edit_gradient(self, y, window, rng):
        t, _, _, velocity = self._flow(y, window, rng)
        source, target = velocity.chunk(2)
        return ((1 - t).square() / t * (source - target)).mean(0, keepdim=True)
