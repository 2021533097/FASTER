"""Edit one image with FASTER or a baseline."""

import argparse
import json
import zlib
from pathlib import Path

import torch
from torchvision.transforms.functional import to_pil_image

from baselines import dps, freedom, ga, itoc, mpgd, tfg
from faster import faster
from models import BACKBONES, ImageModel
from rewards import make_gradient

METHODS = {fn.__name__: fn for fn in (faster, itoc, ga, dps, freedom, tfg, mpgd)}
CONFIGS = Path(__file__).resolve().parent / "configs"


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--method", choices=METHODS, default="faster")
    p.add_argument("--demo", choices=["smile"], help="Run the SD3 smile example")
    p.add_argument("--model", choices=BACKBONES)
    p.add_argument("--task", choices=["face", "human", "style", "counterfactual", "edit"])
    p.add_argument("--image", type=Path)
    p.add_argument("--prompt", help="Target text for face, human or edit")
    p.add_argument("--source-prompt", help="Source text for the SD3 Editing Term")
    p.add_argument("--reference", type=Path, help="Reference image for style transfer")
    p.add_argument("--target-class", type=int, help="ImageNet class index, 0 to 999")
    p.add_argument("--model-path", help="Local Diffusers model directory")
    p.add_argument("--reward-path", help="Local reward checkpoint or directory (see README)")
    p.add_argument("--iterations", type=int, help="Override the iteration count for FASTER, ITOC or GA")
    p.add_argument("--seed", type=int, default=0, help="Base random seed (default: 0)")
    p.add_argument("--item-id", help="Image ID for FASTER reward tasks (default: input filename stem)")
    p.add_argument(
        "--output", type=Path, help="Output image path (default: outputs/<model>_<task>_<method>.png)"
    )
    args = p.parse_args()

    if args.demo:
        if (
            args.method != "faster"
            or args.model not in (None, "sd3")
            or args.task not in (None, "edit")
            or args.prompt
            or args.source_prompt
        ):
            p.error("--demo smile uses FASTER, SD3 and a fixed pair of edit prompts")
        demo = json.loads((CONFIGS / "smile.json").read_text())
        args.model, args.task = "sd3", "edit"
        args.image = args.image or CONFIGS.parent / demo["image"]
        args.source_prompt, args.prompt = demo["source_prompt"], demo["prompt"]
    args.model = args.model or "sd15"
    args.task = args.task or "face"
    if not args.image:
        p.error("--image is required unless running a demo")
    if args.item_id and (args.method != "faster" or args.task == "edit"):
        p.error("--item-id is only used for FASTER reward tasks")
    if not args.image.is_file():
        p.error(f"Image not found: {args.image}")
    if args.task == "edit" and (args.model != "sd3" or args.method != "faster" or not args.source_prompt):
        p.error("edit requires --method faster --model sd3 --source-prompt TEXT")
    if args.task in ("face", "human", "edit") and not args.prompt:
        p.error(f"{args.task} requires --prompt TEXT")
    if args.task == "style" and not (args.reference and args.reference.is_file()):
        p.error("style requires --reference IMAGE")
    if args.task == "counterfactual":
        if args.target_class not in range(1000):
            p.error("counterfactual requires --target-class in [0, 999]")
        if args.reward_path and not Path(args.reward_path).is_file():
            p.error("--reward-path must point to the robust ResNet-50 checkpoint")
    if args.iterations is not None and (args.iterations < 1 or args.method not in ("faster", "itoc", "ga")):
        p.error("--iterations must be positive and is only available for faster, itoc and ga")
    if args.output is None:
        args.output = Path("outputs") / f"{args.model}_{args.demo or args.task}_{args.method}.png"
    if any(args.output.resolve() == path.resolve() for path in (args.image, args.reference) if path):
        p.error("Choose an output path different from the input images")
    if args.demo:
        params = demo["faster"]
    else:
        params = json.loads((CONFIGS / f"{args.model}.json").read_text())[args.task][args.method]
    if args.iterations is not None:
        params["iterations"] = args.iterations
    return args, params


def main():
    args, params = parse_args()
    if not torch.cuda.is_available():
        raise SystemExit("A CUDA-capable GPU and a CUDA build of PyTorch are required.")
    torch.set_num_threads(min(8, torch.get_num_threads()))
    if args.method == "faster":
        torch.backends.cudnn.allow_tf32 = True
        if args.task == "edit":
            torch.backends.cuda.matmul.allow_tf32 = True
            params["seed"] = args.seed
        else:
            item_id = args.item_id or args.image.stem
            params["seed"] = (args.seed * 1000003 + zlib.crc32(item_id.encode())) % (2**31 - 1)

    prompts = [""]
    if args.task == "edit":
        prompts = [args.source_prompt, args.prompt]
    elif args.method == "ga" or (args.method == "faster" and not params["c_p"]):
        prompts = None
    model = ImageModel(args.model, args.model_path, prompts=prompts, method=args.method)
    source = model.encode(args.image)
    gradient = make_gradient(model, args)
    if args.method != "faster":
        torch.manual_seed(args.seed)
    result = METHODS[args.method](model.sampler, source, gradient, **params)
    with torch.no_grad():
        image = model.decode(result)[0]
    if not torch.isfinite(image).all():
        raise FloatingPointError("Non-finite pixels in the edited image.")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if args.method == "faster":
        image = (image * 255).round().byte()
    to_pil_image(image.cpu()).save(args.output)
    print(f"Saved {args.output}")


if __name__ == "__main__":
    main()
