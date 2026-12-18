"""Differentiable rewards. All images are RGB tensors in [0, 1]."""

from pathlib import Path

import torch
import torch.nn.functional as F
from PIL import Image
from torchvision.transforms.functional import pil_to_tensor


def _normalize(image, mean, std):
    mean = image.new_tensor(mean).view(1, 3, 1, 1)
    std = image.new_tensor(std).view(1, 3, 1, 1)
    return (image - mean) / std


def _clip_normalize(image):
    return _normalize(image, (0.48145466, 0.4578275, 0.40821073), (0.26862954, 0.26130258, 0.27577711))


def face(prompt, path, *, faster):
    import clip

    model, _ = clip.load(path or "ViT-L/14", device="cuda", jit=False)
    if faster:
        clip.model.convert_weights(model)
    model.eval().requires_grad_(False)
    text = model.encode_text(clip.tokenize([prompt], truncate=True).cuda())
    if faster:
        text = F.normalize(text)

    def score(image):
        x = F.interpolate(image, (224, 224), mode="bilinear", align_corners=False)
        features = model.encode_image(_clip_normalize(x))
        if faster:
            return (F.normalize(features) * text).sum(dim=1)
        return F.cosine_similarity(features.float(), text.float())

    return score


def human(prompt, path):
    import ImageReward as rm

    if path:
        model = rm.load(str(Path(path) / "ImageReward.pt"), med_config=str(Path(path) / "med_config.json"))
    else:
        model = rm.load("ImageReward-v1.0")
    model.eval().requires_grad_(False)
    tokens = model.blip.tokenizer(
        prompt, padding="max_length", truncation=True, max_length=35, return_tensors="pt"
    ).to("cuda")

    def score(image):
        x = F.interpolate(image, (224, 224), mode="bicubic", align_corners=False, antialias=True)
        return model.score_gard(tokens.input_ids, tokens.attention_mask, _clip_normalize(x))

    return score


def style(reference, path, symmetric):
    from transformers import CLIPVisionModel

    model = CLIPVisionModel.from_pretrained(path or "openai/clip-vit-base-patch16")
    model.eval().requires_grad_(False).cuda()

    def gram(pixels, mode="bicubic"):
        x = F.interpolate(pixels, (224, 224), mode=mode, align_corners=False)
        x = _clip_normalize(x / 255).cuda()
        tokens = model(x, output_hidden_states=True).hidden_states[2][:, 1:]
        return torch.bmm(tokens.transpose(1, 2), tokens)

    with Image.open(reference) as ref:
        pixels = pil_to_tensor(ref.convert("RGB")).unsqueeze(0).float()
    target = gram(pixels.cuda() / 255 * 255) if symmetric else gram(pixels, "bilinear")

    def score(image):
        diff = (gram(image * 255) - target).flatten(1)
        squared = diff.square().sum(1)
        if symmetric:
            squared = squared + 1e-12
        return -squared.sqrt() / 100

    return score


def counterfactual(target, path):
    from huggingface_hub import hf_hub_download
    from torchvision.models import resnet50

    if not path:
        path = hf_hub_download("madrylab/robust-imagenet-models", "resnet50_l2_eps3.ckpt")
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    state = checkpoint.get("model", checkpoint)
    model = resnet50(weights=None)
    weights = {k.removeprefix("module.").removeprefix("model."): v for k, v in state.items()}
    model.load_state_dict({k: weights[k] for k in model.state_dict()})
    model.eval().requires_grad_(False).cuda()

    def score(image):
        image = F.interpolate(image * 255, (224, 224), mode="bilinear", align_corners=False) / 255
        x = _normalize(image, (0.485, 0.456, 0.406), (0.229, 0.224, 0.225))
        return model(x)[:, target]

    return score


def make_gradient(model, args):
    path = args.reward_path
    if args.task == "edit":
        return None
    if args.task == "face":
        score = face(args.prompt, path, faster=args.method == "faster")
    elif args.task == "human":
        score = human(args.prompt, path)
    elif args.task == "style":
        score = style(args.reference, path, symmetric=args.method == "faster" and args.model == "sd3")
    elif args.task == "counterfactual":
        score = counterfactual(args.target_class, path)

    @torch.enable_grad()
    def gradient(latent):
        x = latent.detach().requires_grad_()
        value = score(model.decode(x))
        (grad,) = torch.autograd.grad(value.sum(), x)
        if args.method != "faster" and not torch.isfinite(grad).all():
            raise FloatingPointError("The reward gradient is not finite.")
        return grad

    return gradient
