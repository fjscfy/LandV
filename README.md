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
  <a href="https://arxiv.org/abs/2611.38945"><img src="https://img.shields.io/badge/arXiv-2611.38945-B31B1B?logo=arxiv" alt="arXiv:2611.38945"></a>
  <a href="https://landv-wm.github.io/"><img src="https://img.shields.io/badge/Project-Page-116c68" alt="Project page"></a>
  <a href="inference/README.md"><img src="https://img.shields.io/badge/GitHub-Inference-24292f?logo=github" alt="Inference code"></a>
  <a href="benchmark/README.md"><img src="https://img.shields.io/badge/LandV--Bench-Evaluation-38598b" alt="LandV-Bench evaluation"></a>
  <a href="https://huggingface.co/feng8/LandV"><img src="https://img.shields.io/badge/Hugging_Face-Weights-ffc857?logo=huggingface" alt="LandV weights on Hugging Face"></a>
</p>

## 📰 News

- **2026-11-28** 🤗 We published the [LandV model weights on Hugging Face](https://huggingface.co/feng8/LandV)!
- **2026-11-27** 🎬 We released the [LandV inference code](inference/README.md) for joint video and LiDAR generation!
- **2026-11-27** 📊 We open-sourced the [LandV-Bench evaluation code and metadata](benchmark/README.md)!

...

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

## 📚 Citation

```bibtex
@misc{feng2026landvmultimodalworldmodeling,
  title={LandV: Multimodal World Modeling for Autonomous Driving via Modality-Aligned Asymmetric Dual-Stream Architecture},
  author={Jiasong Feng and Chen Liu and Zhanjie Zhang and Yimeng Li and Mofan Zhou and Kun Zhan and Qilong Wang},
  year={2026},
  eprint={2611.38945},
  archivePrefix={arXiv},
  primaryClass={cs.CV},
  url={https://arxiv.org/abs/2611.38945},
}
```
