# LandV

**Multimodal World Modeling for Autonomous Driving via Modality-Aligned Asymmetric Dual-Stream Architecture**

[Project Page](https://landv-wm.github.io/)

LandV predicts the next 16 frames of six-view video and 360° LiDAR from the first observation and driving conditions.

## Release Plan

- [x] Release the LandV inference code.
- [x] Release LandV-Bench evaluation code and metadata.
- [ ] Release the LandV model weights on Hugging Face.

## Inference

Start with nuScenes mini, its map expansion and the joint LandV weights. [Inference setup](inference/README.md#install)

```bash
python inference/prepare.py --nuscenes /data/nuscenes --version v1.0-mini \
    --scene scene-0061 --output inputs/scene-0061.safetensors
python inference/generate.py --model /path/to/LandV-weights --input inputs/scene-0061.safetensors \
    --prompt "Vehicles moving along a city street." --seed 17 --output-dir predictions
```

## Benchmark

Use nuScenes v1.0-trainval and [generate the evaluation predictions](inference/README.md#benchmark-predictions) or supply your own [prediction files](benchmark/README.md#prediction-format).

```bash
bash benchmark/install.sh
python benchmark/evaluate.py --nuscenes /data/nuscenes --predictions predictions
```

Results are written to `runs/scores.json`. [Benchmark guide](benchmark/README.md) · [License](LICENSE) · [Third-party notices](inference/NOTICE)
