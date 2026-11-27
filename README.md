# LandV

**Multimodal World Modeling for Autonomous Driving via Modality-Aligned Asymmetric Dual-Stream Architecture**

LandV generates six camera views and a 360° LiDAR range image together. Given the first observation and driving conditions, it predicts the next 16 frames at 12 Hz. LandV-Bench can also evaluate predictions from other models.

## Generate a clip

Follow the [inference environment setup](inference/README.md#install), then run the commands below from the repository root. You will need nuScenes mini with the map expansion, and the LandV model directory containing `config.json` and `model.safetensors`. The inference program can also load a Hugging Face model repository by ID.

```bash
python inference/prepare.py --nuscenes /data/nuscenes --version v1.0-mini \
    --scene scene-0061 --output inputs/scene-0061.safetensors
python inference/generate.py --model /path/to/LandV-weights \
    --input inputs/scene-0061.safetensors --prompt "Vehicles moving along a city street." \
    --repeat 0 --seed 17 --output-dir predictions
```

The output `predictions/scene-0061_r0.npz` contains both `video` (RGB bytes) and `depth_m` (radial distance in metres), with a LiDAR validity mask. See the [inference guide](inference/README.md) for object appearance references, local Wan assets and GPU requirements.

## Evaluate predictions

Run the metrics independently. The evaluation manifests, seeds, frame identifiers, calibrations, and object pairs are in [benchmark/data](benchmark/data). The reference commands read the user's nuScenes installation. They can run independently of the LandV generative weights.

| Metric | What it measures | Start here |
| --- | --- | --- |
| FID and FVD | Frame and video quality across six camera views | [Video evaluation](benchmark/README.md) |
| MMD and JSD | Distribution of generated LiDAR sweeps | [LiDAR evaluation](benchmark/LIDAR-OCPR.md#lidar-generation-quality) |
| Global and Object CGQ | Camera–LiDAR geometric agreement | [Cross-modal geometry](benchmark/CGQ.md) |
| OCPR | Object recognition and appearance consistency across views and time | [Object consistency](benchmark/LIDAR-OCPR.md#object-consistency-pass-rate) |

For the paper's reference-assisted comparison, use nuScenes **v1.0-trainval**. Build the appearance features locally from object crops across annotated keyframes, then generate predictions with the registered windows, captions and seeds. See [object reference preparation](inference/preparation/README.md#object-appearance-references) for dependencies and crop selection.

```bash
python inference/prepare_references.py --nuscenes /data/nuscenes --cases benchmark/data/windows.json \
    --device cuda --output inputs/val150-refs.safetensors
python inference/batch.py --nuscenes /data/nuscenes --model /path/to/LandV-weights \
    --reference-features inputs/val150-refs.safetensors \
    --output-dir predictions/val150
```

Then, in the video evaluation environment, build the real reference once and score that directory:

```bash
python -m pip install -r benchmark/requirements-video.txt
python benchmark/video.py reference --nuscenes /data/nuscenes --out runs/reference.npz
python benchmark/video.py score --predictions predictions/val150 --reference runs/reference.npz \
    --method my-model --out runs/video-scores.json
```

The main video and LiDAR comparisons use 150 validation windows and four generations per window. OCPR has its own list of 150 object pairs across 148 windows. The [video reference report](benchmark/data/landv_video_scores.json) gives the published LandV FID and FVD, including all six cameras.

## License

The code is distributed under the [GNU Affero General Public License v3](LICENSE). See the [inference notices](inference/NOTICE) for upstream components. Obtain the [nuScenes data](https://www.nuscenes.org/download), [Wan assets](https://huggingface.co/Wan-AI/Wan2.1-T2V-1.3B), and optional evaluation models under their respective terms.
