<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/landv-wordmark-dark.svg">
    <img src="assets/landv-wordmark.svg" width="248" alt="LandV">
  </picture>
</p>

<h3 align="center">Multimodal World Modeling for Autonomous Driving<br>via Modality-Aligned Asymmetric Dual&#8209;Stream&nbsp;Architecture</h3>

<p align="center">
  Jiasong Feng<sup>1,2</sup>, Chen Liu<sup>2,†</sup>, Zhanjie Zhang<sup>3</sup>, Yimeng Li<sup>2</sup>, Mofan Zhou<sup>2</sup>, Kun Zhan<sup>2</sup>, Qilong Wang<sup>1,*</sup><br>
  <sup>1</sup> Tianjin University &nbsp; · &nbsp; <sup>2</sup> Li Auto Inc. &nbsp; · &nbsp; <sup>3</sup> Zhejiang University<br>
  <sup>†</sup> Project lead &nbsp; · &nbsp; <sup>*</sup> Corresponding author
</p>

<p align="center">
  <img src="https://img.shields.io/badge/arXiv-pending-666666?logo=arxiv" alt="arXiv pending">
  <a href="https://landv-wm.github.io/"><img src="https://img.shields.io/badge/Project-Page-116c68" alt="Project page"></a>
  <a href="inference/README.md"><img src="https://img.shields.io/badge/GitHub-Inference-24292f?logo=github" alt="Inference code"></a>
  <a href="benchmark/README.md"><img src="https://img.shields.io/badge/LandV--Bench-Evaluation-38598b" alt="LandV-Bench evaluation"></a>
  <a href="https://huggingface.co/feng8/LandV"><img src="https://img.shields.io/badge/Hugging_Face-Weights-ffc857?logo=huggingface" alt="LandV weights on Hugging Face"></a>
</p>

LandV predicts the next 16 frames of six-view video and 360° LiDAR from the first observation and driving conditions.

## Release Plan

- [x] Release the LandV inference code.
- [x] Release LandV-Bench evaluation code and metadata.
- [x] Release the LandV model weights on Hugging Face.
- [ ] Release a controllable generation benchmark covering scene conditions, dynamic objects, and ego trajectories.
- [ ] Evaluate LandV-generated views for novel-view synthesis with 3D Gaussian Splatting (3DGS).

## 🚀 Inference

Start with nuScenes mini, its map expansion and the joint LandV weights. [Inference setup](inference/README.md#install)

```bash
python inference/prepare.py --nuscenes /data/nuscenes --version v1.0-mini \
    --scene scene-0061 --output inputs/scene-0061.safetensors
python inference/generate.py --model feng8/LandV --input inputs/scene-0061.safetensors \
    --prompt "Vehicles moving along a city street." --seed 17 --output-dir predictions
```

## 📊 Benchmark

Use nuScenes v1.0-trainval and [generate the evaluation predictions](inference/README.md#benchmark-predictions) or supply your own [prediction files](benchmark/README.md#prediction-format).

```bash
bash benchmark/install.sh
python benchmark/evaluate.py --nuscenes /data/nuscenes --predictions predictions
```

Results are written to `runs/scores.json`. [Benchmark guide](benchmark/README.md) · [License](LICENSE) · [Third-party notices](inference/NOTICE)
