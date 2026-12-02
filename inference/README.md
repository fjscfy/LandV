# LandV inference

## Install

Run from the repository root on Linux with Python 3.10 and a bfloat16-capable CUDA GPU. The reference setup uses an 80 GB A100.

```bash
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.4.0 --index-url https://download.pytorch.org/whl/cu124
python -m pip install -r inference/requirements.txt -r inference/requirements-prepare.txt
```

PyTorch provides the default attention kernel when FlashAttention is unavailable. The reference runs used FlashAttention 2.6.3.

## One clip

Extract nuScenes mini and its map expansion under one directory. The commands below download the joint weights on first use. For offline use, pass a directory containing `model.safetensors` and `config.json` to `--model`. [nuScenes downloads](https://www.nuscenes.org/download) · [LandV weights](https://huggingface.co/feng8/LandV)

```bash
python inference/prepare.py --nuscenes /data/nuscenes --version v1.0-mini --scene scene-0061 \
    --output inputs/scene-0061.safetensors
python inference/generate.py --model feng8/LandV --input inputs/scene-0061.safetensors \
    --prompt "Vehicles moving along a city street." --seed 17 --output-dir predictions
```

The output `predictions/scene-0061_r0.npz` contains the first observation and 16 predicted frames at 12 Hz. RGB at index 0 is the VAE reconstruction. The default sampler uses 30 Euler steps and shift 5. Wan's VAE, text encoder and tokenizer download on first use. For offline inference pass their local directory with `--wan`. [Wan assets](https://huggingface.co/Wan-AI/Wan2.1-T2V-1.3B)

## Benchmark predictions

Use nuScenes v1.0-trainval. For each 17-frame window, sample one eligible crop per object from keyframes outside the window. Prepare both window lists before generating benchmark predictions. [Object reference preparation](preparation/README.md#object-appearance-references)

```bash
python -m pip install torch==2.4.0 torchvision==0.19.0 timm==1.0.22
python inference/prepare_references.py --nuscenes /data/nuscenes \
    --cases benchmark/data/windows.json benchmark/data/ocpr_windows.json \
    --device cuda --output inputs/val150-refs.safetensors
python inference/batch.py --nuscenes /data/nuscenes --model feng8/LandV \
    --reference-features inputs/val150-refs.safetensors --output-dir predictions/val150
python inference/batch.py --nuscenes /data/nuscenes --model feng8/LandV \
    --reference-features inputs/val150-refs.safetensors --cases benchmark/data/ocpr_windows.json \
    --output-dir predictions/ocpr
```

For a run without appearance references, omit `--reference-features`. Batch generation uses the released captions and seeds and skips matching outputs on a rerun. Use `--limit 1 --repeat 0` to try a single rollout. Score the predictions with [LandV-Bench](../benchmark/README.md).

For the downstream 3D reconstruction task, use its [separate windows and generation command](../benchmark/reconstruction/).
