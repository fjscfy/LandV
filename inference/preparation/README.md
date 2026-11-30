# Preparing sensor conditions

Run from the repository root with Python 3.10+ and the dependencies in `inference/requirements-prepare.txt`. Extract nuScenes v1.0-mini or v1.0-trainval, including the camera and LiDAR samples and sweeps, metadata and map expansion JSONs, under a common directory. [nuScenes data and map expansion](https://www.nuscenes.org/nuscenes#download)

The following CPU example produces a ready-to-use condition file from the first 17 front-camera observations of scene-0061. Change the zero-based `--start-frame` to select a later window.

```sh
python -m pip install -r inference/requirements-prepare.txt
python inference/prepare.py --nuscenes /data/nuscenes --version v1.0-mini \
    --scene scene-0061 --output inputs/mini.safetensors
```

For published video and LiDAR benchmark windows, use the trainval release and the frozen sensor filenames. For OCPR, its case ID selects the frozen six-view camera observations and LiDAR sweeps. Pose, map and object tracks are conditions for the whole window. Only the first six RGB images and the first LiDAR scan are read as observations.

```sh
python inference/prepare.py --nuscenes /data/nuscenes \
    --cases benchmark/data/windows.json --scene scene-0003 --output inputs/scene-0003.safetensors
python inference/prepare.py --nuscenes /data/nuscenes \
    --cases benchmark/data/ocpr_windows.json \
    --case-id scene-0003:e617edf72860495abd928aaf57dfa5fa2 --output inputs/ocpr-case.safetensors
```

The bundle contains the measured first frame, projected maps, per-view and panoramic box rasters, box tokens, ray geometry, beam elevations and calibration for cross-modal routing. Native windows carry official front-camera sweep tokens. Benchmark windows retain their protocol tokens. The SDK interpolates nuScenes annotations at camera sweeps. The protocol sensor filenames select observations when available. Other sensors use the closest observation to the target timestamp. The camera sequence is front-left, front, front-right, back-right, back, back-left.

### Object appearance references

Without `--reference-features`, each box uses its learned instance embedding. When a reference is available, the video and LiDAR branches use the same 384-dimensional DINOv2 feature for that object.

For each object in a 17-frame window, the script samples one eligible crop of that same instance uniformly from annotated camera views before or after the window. Both endpoints are excluded. If no crop qualifies, the object uses only its learned embedding. The default sampling seed is 0. Use `--seed` to change the draw, and pass the same `--start-frame` to both commands when selecting a later native window.

```sh
python -m pip install torch==2.4.0 torchvision==0.19.0 timm==1.0.22
python inference/prepare_references.py --nuscenes /data/nuscenes --version v1.0-mini \
    --scene scene-0061 --device cuda --output inputs/scene-0061-refs.safetensors
python inference/prepare.py --nuscenes /data/nuscenes --version v1.0-mini --scene scene-0061 \
    --reference-features inputs/scene-0061-refs.safetensors --output inputs/mini-with-refs.safetensors
```

To prepare both benchmark window lists in one file, run the following commands from the repository root. Each window gets its own references, including when several windows belong to the same scene.

```sh
python inference/prepare_references.py --nuscenes /data/nuscenes \
    --cases benchmark/data/windows.json benchmark/data/ocpr_windows.json \
    --device cuda --output inputs/val150-refs.safetensors
python inference/batch.py --nuscenes /data/nuscenes --model /path/to/LandV \
    --reference-features inputs/val150-refs.safetensors --output-dir predictions/val150
```

Rebuild reference files created by older versions of this script before using them with the updated commands. For custom crops, supply a JSON object mapping each 32-character nuScenes instance token to an image path relative to the JSON file. Run `python inference/prepare_references.py --images crops.json --output inputs/refs.safetensors`. This uses the supplied image for that instance in every window.

The encoder downloads `timm/vit_small_patch14_dinov2.lvd142m` on first use. For offline use, pass `--checkpoint /path/to/model.safetensors`. The encoder resizes RGB crops to 224 × 224, applies ImageNet normalization, and averages DINOv2 patch embeddings. [DINOv2-S/14 weights](https://huggingface.co/timm/vit_small_patch14_dinov2.lvd142m)

Use a text prompt with the resulting bundle. The raw-data path supplies no first-frame VAE latent or text embedding. The reported experiments used preprocessed annotations. The batch inference command uses the released scene captions. Regenerating conditions from raw data can produce different predictions.
