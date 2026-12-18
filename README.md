# FASTER

**Fast Adjoint Stochastic Transport for Endpoint Refinement in Reward-Guided Image Editing**

Yimiao Zhou, Zejia Zhong, Jingya Wang, Ye Shi · [ICLR 2027](https://openreview.net/forum?id=bF569Sxzvn)

![SD3 Editing Term smile demo. The original portrait is on the left and the FASTER edit is on the right.](examples/sd3_smile_demo.png)

[Run the SD3 Editing Term demo](#smile-demo-sd3-editing-term) with `python run.py --demo smile`.

Edit a single image with FASTER, ITOC, latent gradient ascent (GA), DPS, FreeDoM, TFG or MPGD. The same command supports Stable Diffusion 1.5 (`sd15`, 512×512) and Stable Diffusion 3 Medium (`sd3`, 768×768).

## Install

Use Linux, Git, Python 3.12 with `venv`, and an NVIDIA GPU with a driver compatible with CUDA 12.8. We tested [PyTorch 2.9.1](https://pytorch.org/get-started/previous-versions/) on a 24 GB RTX 4090 D. SD3 needs more memory than SD1.5, especially with ITOC. Use `nvidia-smi` to check free VRAM before running.

Clone the repository with a GitHub account that has access. Run the examples from the repository root.

```bash
git clone https://github.com/2021533097/FASTER.git
cd FASTER
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --timeout 120 -r requirements.txt
python -m pip check
python -c "import torch; print(torch.__version__, torch.version.cuda); assert torch.cuda.is_available(), 'CUDA unavailable'"
```

If you already use `uv`, you can run `uv pip install -r requirements.txt` for the installation step in the activated environment. Keep the dependency and CUDA checks above.

## Quick start

With internet access the examples fetch the models on first use. For ModelScope or offline use, follow [Download weights](#download-weights) and [Run with local weights](#run-with-local-weights).

### Reward-guided editing (SD1.5)

```bash
python run.py --image examples/face.png --prompt "A smiling man."
```

This optimizes the face CLIP reward and saves `outputs/sd15_face_faster.png`. Set `--output path/to/edit.png` to keep a separate result. Repeating a command overwrites its output.

### Smile demo (SD3 Editing Term)

For automatic SD3 downloads, request access on the [SD3 Medium model page](https://huggingface.co/stabilityai/stable-diffusion-3-medium-diffusers). After approval, sign in with a Hugging Face token that can read the model.

```bash
huggingface-cli login
python run.py --demo smile
```

This edits [the example portrait](examples/face.png) from “A serious man.” to “A smiling man.” and saves `outputs/sd3_smile_faster.png`. The [smile preset](configs/smile.json) uses the Editing Term alone, with 20 outer iterations, 16 simulation steps and a fixed Brownian path for the output. Supply `--image` to use another portrait.

## Baselines

Change `--method` to run one method, or use the loop below to run all seven on the same input.

```bash
for method in faster itoc ga dps freedom tfg mpgd; do
    python run.py --method "$method" --model sd15 --task face \
        --image examples/face.png --prompt "A smiling man."
done
```

To repeat the comparison on SD3, replace `--model sd15` with `--model sd3` after setting up SD3 access. Each result is saved to `outputs/<model>_face_<method>.png`.

## Other tasks

Each of the seven methods supports the following tasks as well as `face`.

```bash
python run.py --task human --image examples/nature.png \
    --prompt "A beautiful landscape, detailed photography"

python run.py --task style --image examples/nature.png \
    --reference examples/style_ref.png

python run.py --task counterfactual --image examples/ladybug.png --target-class 321
```

`--target-class` takes a zero-based ImageNet index (0–999). Input images are resized to the model's square resolution. Defaults are in [sd15.json](configs/sd15.json) and [sd3.json](configs/sd3.json). Set `--seed` to change the random seed (default 0). For FASTER, ITOC and GA, `--iterations` overrides the number of outer iterations.

FASTER uses 16 simulation steps on SD1.5 and 28 on SD3 for the four reward tasks. For `face`, the default reward weight `face.faster.c_r` is 1280 on SD1.5 and 20480 on SD3.

FASTER derives a per-image seed from the base seed and the input filename stem for reward tasks. Use `--item-id face` to keep the example's seed if you rename `face.png`. Editing Term runs use the base seed directly. GPU results can vary slightly between runs.

### FASTER Editing Term

Use `--task edit` for a custom pair of source and target descriptions with the general preset in [sd3.json](configs/sd3.json).

```bash
python run.py --method faster --model sd3 --task edit --image examples/face.png \
    --source-prompt "A portrait of a man with a beard." \
    --prompt "A portrait of a man with a beard wearing black sunglasses."
```

## Download weights

Choose **one hub** and download only the backbone and reward for your task. Both columns provide the same weight files used here. Follow the model provider's license and access requirements.

| Component | Hugging Face | ModelScope | Local path |
| --- | --- | --- | --- |
| SD1.5 | [SD1.5](https://huggingface.co/stable-diffusion-v1-5/stable-diffusion-v1-5) | [SD1.5](https://modelscope.cn/models/AI-ModelScope/stable-diffusion-v1-5) | `weights/sd15/` |
| SD3 Medium | [SD3 Diffusers](https://huggingface.co/stabilityai/stable-diffusion-3-medium-diffusers) | [SD3 Diffusers](https://modelscope.cn/models/AI-ModelScope/stable-diffusion-3-medium-diffusers) | `weights/sd3/` |
| `face` | [CLIP ViT-L/14](https://huggingface.co/shiertier/clip_interrogator/blob/main/ViT-L-14.pt) | [CLIP ViT-L/14](https://modelscope.cn/models/iic/cv_clip-interrogator) | `weights/ViT-L-14.pt` |
| `human` | [ImageReward](https://huggingface.co/zai-org/ImageReward) | [ImageReward](https://modelscope.cn/models/ZhipuAI/ImageReward) | `weights/ImageReward/` |
| `human` tokenizer | [BERT](https://huggingface.co/google-bert/bert-base-uncased) | [BERT](https://modelscope.cn/models/google-bert/bert-base-uncased) | `weights/bert-base-uncased/` |
| `style` | [CLIP ViT-B/16](https://huggingface.co/openai/clip-vit-base-patch16) | [CLIP ViT-B/16](https://modelscope.cn/models/openai-mirror/clip-vit-base-patch16) | `weights/clip-vit-base-patch16/` |
| `counterfactual` | [MadryLab ResNet-50](https://huggingface.co/madrylab/robust-imagenet-models/blob/main/resnet50_l2_eps3.ckpt) | [MadryLab ResNet-50](https://modelscope.cn/models/madrylab/robust-imagenet-models) | `weights/resnet50_l2_eps3.ckpt` |

`--demo smile` and `--task edit` need only SD3 Medium. Use a Diffusers directory with its subfolders intact. The commands below select one copy of each weight, about 4.3 GB for SD1.5 or 15.5 GB for SD3.

<details>
<summary>Hugging Face download commands</summary>

Use `huggingface-cli login` before downloading SD3.

```bash
# SD1.5
huggingface-cli download stable-diffusion-v1-5/stable-diffusion-v1-5 --local-dir weights/sd15 \
    --include model_index.json 'scheduler/*' 'tokenizer/*' text_encoder/config.json \
    text_encoder/model.safetensors unet/config.json unet/diffusion_pytorch_model.safetensors \
    vae/config.json vae/diffusion_pytorch_model.safetensors

# SD3 Medium
huggingface-cli download stabilityai/stable-diffusion-3-medium-diffusers --local-dir weights/sd3 \
    --include model_index.json 'scheduler/*' 'tokenizer*/*' '*/config.json' '*/*fp16*'

# face
huggingface-cli download shiertier/clip_interrogator ViT-L-14.pt --local-dir weights

# human
huggingface-cli download zai-org/ImageReward ImageReward.pt med_config.json --local-dir weights/ImageReward
huggingface-cli download google-bert/bert-base-uncased config.json tokenizer_config.json vocab.txt \
    --local-dir weights/bert-base-uncased

# style
huggingface-cli download openai/clip-vit-base-patch16 config.json pytorch_model.bin \
    --local-dir weights/clip-vit-base-patch16

# counterfactual
huggingface-cli download madrylab/robust-imagenet-models resnet50_l2_eps3.ckpt --local-dir weights
```

</details>

<details>
<summary>ModelScope download commands</summary>

Install the optional [ModelScope CLI](https://github.com/modelscope/modelscope_hub) in the active environment.

```bash
python -m pip install modelscope-hub==0.7.3
```

```bash
# SD1.5
modelscope download AI-ModelScope/stable-diffusion-v1-5 --local-dir weights/sd15 \
    --include model_index.json 'scheduler/*' 'tokenizer/*' text_encoder/config.json \
    text_encoder/model.safetensors unet/config.json unet/diffusion_pytorch_model.safetensors \
    vae/config.json vae/diffusion_pytorch_model.safetensors

# SD3 Medium
modelscope download AI-ModelScope/stable-diffusion-3-medium-diffusers --local-dir weights/sd3 \
    --include model_index.json 'scheduler/*' 'tokenizer*/*' '*/config.json' '*/*fp16*'

# face
modelscope download iic/cv_clip-interrogator ViT-L-14.pt --local-dir weights

# human
modelscope download ZhipuAI/ImageReward ImageReward.pt med_config.json --local-dir weights/ImageReward
modelscope download google-bert/bert-base-uncased config.json tokenizer_config.json vocab.txt \
    --local-dir weights/bert-base-uncased

# style
modelscope download openai-mirror/clip-vit-base-patch16 config.json pytorch_model.bin \
    --local-dir weights/clip-vit-base-patch16

# counterfactual
modelscope download madrylab/robust-imagenet-models resnet50_l2_eps3.ckpt --local-dir weights
```

</details>

The `face` loader needs the original [OpenAI CLIP checkpoint](https://openaipublic.azureedge.net/clip/models/b8cca3fd41ae0c99ba7e8951adf17d267cdb84cd88be6f7c2e0eca1737a03836/ViT-L-14.pt) in `.pt` format. Both links in the table are mirrors. Verify the file before loading it.

```bash
echo "b8cca3fd41ae0c99ba7e8951adf17d267cdb84cd88be6f7c2e0eca1737a03836  weights/ViT-L-14.pt" | sha256sum -c -
```

## Run with local weights

Pass the backbone directory to `--model-path` and the reward file or directory to `--reward-path`. Pick the example that matches your downloads. To switch a reward task to SD3, use `--model sd3` and point `--model-path` to the SD3 directory. For a baseline, add `--method` and its name to any reward task.

```bash
export HF_HUB_OFFLINE=1

python run.py --model sd15 --task face --image examples/face.png \
    --prompt "A smiling man." --model-path weights/sd15 --reward-path weights/ViT-L-14.pt

python run.py --demo smile --model-path weights/sd3

python run.py --task style --image examples/nature.png --reference examples/style_ref.png \
    --model-path weights/sd15 --reward-path weights/clip-vit-base-patch16

python run.py --task counterfactual --image examples/ladybug.png --target-class 321 \
    --model-path weights/sd15 --reward-path weights/resnet50_l2_eps3.ckpt
```

ImageReward looks up `bert-base-uncased` relative to the working directory. Run the offline `human` example in a subshell so it can find the downloaded tokenizer.

```bash
(
    cd weights || exit 1
    HF_HUB_OFFLINE=1 python ../run.py --task human --image ../examples/nature.png \
        --prompt "A beautiful landscape, detailed photography" --model-path sd15 \
        --reward-path ImageReward --output ../outputs/sd15_human_faster.png
)
```

Run `unset HF_HUB_OFFLINE` to re-enable automatic Hugging Face downloads.

## Citation

```bibtex
@inproceedings{zhou2027faster,
  title     = {{FASTER}: Fast Adjoint Stochastic Transport for Endpoint Refinement in Reward-Guided Image Editing},
  author    = {Yimiao Zhou and Zejia Zhong and Jingya Wang and Ye Shi},
  booktitle = {The Fifteenth International Conference on Learning Representations},
  year      = {2027},
  url       = {https://openreview.net/forum?id=bF569Sxzvn}
}
```

## Acknowledgments

The baseline implementations and example images build on [ITOC](https://github.com/jinhojsk515/ITOC). Its [MIT license](LICENSE) is included. MPGD uses a DDIM update on SD1.5 and a flow adaptation on SD3.
