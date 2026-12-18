"""Stable Diffusion backbones and the shared image/latent conversion."""

from pathlib import Path

import numpy as np
import torch
from diffusers import AutoencoderKL
from PIL import Image, ImageOps
from torchvision.transforms.functional import to_tensor

from .sd15 import SD15
from .sd3 import SD3

BACKBONES = {"sd15": SD15, "sd3": SD3}


class ImageModel:
    def __init__(self, family, path=None, *, prompts=None, method="faster"):
        backbone = BACKBONES[family]
        self.size = backbone.size
        self.faster = method == "faster"
        path = path or backbone.repo
        options = {}
        if family == "sd3" and (
            not Path(path).is_dir() or (Path(path) / "vae/diffusion_pytorch_model.fp16.safetensors").exists()
        ):
            options["variant"] = "fp16"

        # GA and reward-only FASTER runs only need the VAE.
        self.sampler = None
        if prompts is not None:
            self.sampler = backbone(path, prompts, method, **options)
        if family == "sd3" and self.faster:
            options["torch_dtype"] = torch.float16
        self.vae = AutoencoderKL.from_pretrained(path, subfolder="vae", **options)
        self.vae.eval().requires_grad_(False).float().cuda()
        if family == "sd3" and (not self.faster or prompts is None or len(prompts) == 1):
            # Diffusers 0.31 enables checkpointed decoding only in training mode.
            self.vae.decoder.train()
            self.vae.enable_gradient_checkpointing()
        self.scale = self.vae.config.scaling_factor
        self.shift = self.vae.config.shift_factor or 0.0

    @torch.no_grad()
    def encode(self, image_path):
        with Image.open(image_path) as image:
            image = ImageOps.exif_transpose(image).convert("RGB")
            mode = Image.Resampling.BICUBIC if self.faster else Image.Resampling.LANCZOS
            image = image.resize((self.size, self.size), mode)
        if self.faster:
            pixels = torch.from_numpy(np.array(image)).permute(2, 0, 1).float() / 127.5 - 1
        else:
            pixels = 2 * to_tensor(image) - 1
        mean = self.vae.encode(pixels.unsqueeze(0).cuda()).latent_dist.mean
        return (mean - self.shift) * self.scale

    def decode(self, z):
        pixels = self.vae.decode(z / self.scale + self.shift).sample
        return (pixels.float().clamp(-1, 1) + 1) / 2
