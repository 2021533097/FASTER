"""DDIM inversion and sampling for Stable Diffusion 1.5."""

import torch
from diffusers import DDIMScheduler, DDPMScheduler, UNet2DConditionModel
from transformers import CLIPTextModel, CLIPTokenizer


class SD15:
    repo = "stable-diffusion-v1-5/stable-diffusion-v1-5"
    size = 512
    steps = 50
    itoc_decay = 0.95

    @torch.no_grad()
    def __init__(self, path, prompts, method):
        tokenizer = CLIPTokenizer.from_pretrained(path, subfolder="tokenizer")
        encoder = CLIPTextModel.from_pretrained(path, subfolder="text_encoder")
        ids = tokenizer(prompts, padding="max_length", max_length=77, truncation=True, return_tensors="pt")
        if method == "faster":
            encoder.cuda()
        self.text = encoder(ids.input_ids.to(encoder.device)).last_hidden_state.cuda()
        self.denoiser = UNet2DConditionModel.from_pretrained(path, subfolder="unet")
        self.denoiser.eval().requires_grad_(False).cuda()
        if method == "faster":
            self.denoiser.half()
            self.alphas = DDPMScheduler.from_pretrained(path, subfolder="scheduler").alphas_cumprod.cuda()
            return
        schedule = DDIMScheduler.from_pretrained(path, subfolder="scheduler")
        self.alphas = schedule.alphas_cumprod.cuda()
        stride = len(self.alphas) // self.steps
        self.times = torch.arange(len(self.alphas) - 1, 0, -stride, device="cuda")
        # ITOC indexes a schedule with a clean state at position zero.
        alpha = self.alphas[self.times - 1]
        self.a = torch.cat([alpha, schedule.final_alpha_cumprod.cuda().view(1)])
        self.ratio = self.a[:-1] / self.a[1:]
        self.guidance = self.ratio / self.ratio.mean()
        self.dt = torch.full_like(alpha, 1 / self.steps)

    def predict(self, x, t):
        text = self.text.to(x.dtype).expand(len(x), -1, -1)
        return self.denoiser(x, t, encoder_hidden_states=text).sample

    @torch.no_grad()
    def invert(self, x, i):
        eps = self.predict(x, self.times[i])
        a, b = self.a[i], self.a[i + 1]
        clean = (x - (1 - b).sqrt() * eps) / b.sqrt()
        return a.sqrt() * clean + (1 - a).sqrt() * eps

    def step(self, x, i):
        eps = self.predict(x, self.times[i])
        a, b = self.a[i], self.a[i + 1]
        clean = (x - (1 - a).sqrt() * eps) / a.sqrt()
        return b.sqrt() * clean + (1 - b).sqrt() * eps, clean

    def correction(self, i, delta, clean_delta):
        return delta / self.ratio[i].sqrt() + self.a[i + 1].sqrt() * clean_delta

    def renoise(self, x, i):
        ratio = self.ratio[i]
        return ratio.sqrt() * x + (1 - ratio).sqrt() * torch.randn_like(x)

    @torch.inference_mode()
    def prior(self, y, rng):
        t = torch.randint(100, 401, (1,), device=y.device, generator=rng)
        eps = torch.randn(y.shape, device=y.device, generator=rng)
        noise = torch.cat((eps, -eps))
        a = self.alphas[t].sqrt()
        sigma = (1 - self.alphas[t]).sqrt()
        x = a * y + sigma * noise
        pred = self.predict(x.to(self.denoiser.dtype), t.expand(len(x))).float()
        return (a / sigma * (pred - noise)).mean(0, keepdim=True)
