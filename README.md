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

LandV jointly generates six-view RGB video and 360° LiDAR sequences under controls for ego motion, vehicle layout and weather. [Watch the synchronized camera and LiDAR demos](https://landv-wm.github.io/#videos).

## 📰 News

- **2026-12-02** 🧊 We released a [3D reconstruction task](benchmark/reconstruction/) for LandV-Bench, with results across all 150 nuScenes validation scenes!
- **2026-11-28** 🤗 We published the [LandV model weights on Hugging Face](https://huggingface.co/feng8/LandV)!
- **2026-11-27** 🎬 We released the [LandV inference code](inference/README.md) for joint video and LiDAR generation!
- **2026-11-27** 📊 We open-sourced the [LandV-Bench evaluation code and metadata](benchmark/README.md)!

...

## 🧩 Method

LandV pairs a pretrained video diffusion model with a lightweight LiDAR branch that predicts range and return validity directly. Geometry-guided attention connects each camera to the LiDAR sector it can see. During training, Adaptive Reciprocal Alignment (ARA) uses 3D object correspondences to guide the less accurately aligned attention direction.

![LandV architecture with separate video and LiDAR streams and a local geometry refinement head](assets/architecture.webp)

*The two streams exchange features during denoising, and Local Geometry Refinement (LGR) recovers fine structure in the LiDAR range map.*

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

## 📈 Results on LandV-Bench

### Table 1. Generation quality on nuScenes

The joint LandV model lowers video FVD from **38.89 to 30.45** and LiDAR MMD from **0.94 to 0.30** compared with its single-modality variants.

<p align="center">
  <a href="assets/table-1-generation.png"><img src="assets/table-1-generation.png" width="850" alt="Paper Table 1. Video, LiDAR and multimodal generation quality on nuScenes, including FID, FVD, MMD, JSD and cross-modal geometric quality."></a>
</p>

### Table 2. Object consistency on nuScenes (% ↑)

When both view and time change, LandV’s Object Consistency Pass Rate rises from **36%** for video alone to **82%** for joint generation (41 of 50 pairs).

<p align="center">
  <a href="assets/table-2-ocpr.png"><img src="assets/table-2-ocpr.png" width="470" alt="Paper Table 2. Object consistency pass rates across views, across time and across both. LandV achieves 78.0% overall."></a>
</p>

### Downstream task · 3D reconstruction

For SplatAD fitted to LandV clips, adding generated LiDAR reduces range MAE on held-out real scans by **77.4%**, from **14.520 m** to **3.288 m**.

<table align="center">
  <thead>
    <tr><th rowspan="2" align="left">Source</th><th colspan="2">RGB fit</th><th colspan="2">RGB + LiDAR fit</th></tr>
    <tr><th>PSNR&nbsp;↑</th><th>MAE&nbsp;↓</th><th>PSNR&nbsp;↑</th><th>MAE&nbsp;↓</th></tr>
  </thead>
  <tbody>
    <tr><td><strong>LandV</strong></td><td align="right">23.620</td><td align="right">14.520</td><td align="right">23.723</td><td align="right">3.288</td></tr>
    <tr><td>UniScene</td><td align="right">18.347</td><td align="right">14.600</td><td align="right">18.425</td><td align="right">5.438</td></tr>
    <tr><td>Real sensors</td><td align="right">28.119</td><td align="right">14.627</td><td align="right">28.656</td><td align="right">2.507</td></tr>
  </tbody>
</table>

PSNR (dB) and range MAE (m) are measured at held-out poses on the same trajectory in 150 scenes. The real-sensor row fits SplatAD to measured data. LandV generation uses first-frame RGB and LiDAR, and UniScene uses first-frame RGB. [Example renderings](https://landv-wm.github.io/#reconstruction) · [All six metrics](benchmark/reconstruction/#reference-results) · [Per-scene scores](benchmark/reconstruction/data/per_scene.csv)

To reproduce the table and paired confidence intervals on CPU, run `python benchmark/reconstruction/summary.py` with NumPy installed.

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
