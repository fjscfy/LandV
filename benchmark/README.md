# LandV-Bench

[CGQ evaluation](CGQ.md) · [LiDAR MMD/JSD and OCPR evaluation](LIDAR-OCPR.md)

## FID and FVD

The main video benchmark evaluates 16 future frames at 12 Hz from the beginning of each of the 150 nuScenes validation scenes. Each prediction contains the initial observation and four independently seeded rollouts are evaluated per scene. Ground truth contributes one clip per scene. The published pooled LandV scores are **7.57 FID** and **30.45 FVD**. The six per-camera scores, view means and repeat-level scores are available in [the reference report](data/landv_video_scores.json).

### Install

Use Python 3.10 or 3.11. A CUDA-capable PyTorch installation is recommended for the full benchmark. Run these commands from the repository root. If you need a particular CUDA build, install matching PyTorch and torchvision wheels in this environment first.

```sh
python -m venv .venv
. .venv/bin/activate
python -m pip install -r benchmark/requirements-video.txt
python benchmark/video.py setup
```

Setup downloads two public network weights and the two pinned W-CODA Python modules into `~/.cache/landv-bench`. It verifies their SHA-256 digests before use. To share these files between machines, copy the directory and pass `--cache /path/to/cache` to setup, reference and score. Feature extraction requires only these backends, the listed Python packages and the evaluation inputs. [pytorch-fid](https://github.com/mseitzer/pytorch-fid) · [W-CODA Track 2, pinned revision](https://github.com/pixeli99/W-CODA2024-Track2/tree/e194e95253c34441fa6daa90e3f273d2e67cd6e1)

### Build the real-data reference once

Download and extract the nuScenes **v1.0-trainval camera blobs**, including the camera sweeps. Set `--nuscenes` to the directory containing `samples/CAM_*` and `sweeps/CAM_*`. The included window and filename manifests select the original JPEGs directly. Building these features requires no generated predictions, annotation pickle or nuScenes SDK. [nuScenes downloads](https://www.nuscenes.org/nuscenes#download) · [Window tokens and timestamps](data/windows.json) · [Camera filenames](data/camera_files.json)

```sh
python benchmark/video.py reference --nuscenes /data/nuscenes --out runs/val150-video.npz
```

The reference contains approximately 114 MiB of features. Reuse it to evaluate any number of methods. Once it is built, scoring requires only this feature file, the public backends, and your predictions. An existing reference file is validated and reused. If you replace or repair the underlying JPEGs, write a new reference.

### Provide predictions

Save one NPZ per scene and repeat, for example `predictions/scene-0003_r0.npz`. Use each actual generation seed from the [frozen seed table](data/seed_table.json). Its `scenes` dictionary is keyed by `scene_token`, and `repeats` provides the noise and box seeds for each rollout. The camera axis follows `CAM_FRONT_LEFT, CAM_FRONT, CAM_FRONT_RIGHT, CAM_BACK_RIGHT, CAM_BACK, CAM_BACK_LEFT`.

| NPZ field | Contents |
| --- | --- |
| `video` | RGB `uint8`, ordered `(17, 6, 3, H, W)`. Index 0 is the conditioning frame and indices 1–16 are predictions. |
| `tokens` | 17 Unicode frame tokens from the generated window, in time order. |
| `scene`, `camera_names` | Scene name as a scalar and the six camera names as a Unicode array. |
| `repeat`, `seed` | Integer scalars. Repeat is 0–3 and seed is the corresponding `noise_seed`. |
| `token_indices` | Optional integer array `0..16`. |
| `alignment_version` | Optional for already aligned inputs. If present, it must equal `common_fov_clip_round_v2`. |

For native LandV predictions use the default `--geometry landv` (480 × 832). For predictions in the **original** nuScenes pixel geometry use `--geometry raw` (900 × 1600). For other native training crops, first map the raw-image rectangle `(87.5, 52.0, 1512.5, 850.0)` through the corresponding raw-to-native affine. Apply the resulting fractional box to each channel as float32 using Pillow bicubic resize to 224 × 400, then clip to [0,255], round once, and pass `--geometry aligned`. Heights precede widths here. The exact transformation for LandV is in [video_protocol.py](video_protocol.py).

```python
import numpy as np

# case and repeat_record correspond to the window and seeds used by the generator.
np.savez(f"predictions/{case['scene']}_r{repeat_record['repeat']}.npz",
         video=rgb_t_v_c_h_w,
         scene=case["scene"], tokens=np.asarray(frame_tokens),
         camera_names=np.asarray(camera_names),
         repeat=repeat_record["repeat"], seed=repeat_record["noise_seed"])
```

### Evaluate

```sh
python benchmark/video.py check --predictions predictions
python benchmark/video.py score --predictions predictions --reference runs/val150-video.npz \
    --method my-model --out runs/my-model-video.json
```

`check` validates all 600 window/repeat identities, pixel-array headers, camera order and seeds without loading either network. For a diagnostic subset, give the same `--limit N` to reference, check and score, with at least two scenes for scoring. Subset reports carry `full_cohort: false`. Use `--device cpu` or `--device cuda:0` to select the extraction device.

FID compares 57,600 predicted images with 14,400 real images using 2,048-dimensional pytorch-fid Inception pool3 features. FVD compares 3,600 predicted single-camera clips with 900 real clips. Each aligned frame is resized to 225 × 400 and cropped to rows 1–224 before the W-CODA VideoGPT I3D preprocessing and classifier. Each clip yields 400 logits. Both metrics pool the feature vectors across all cameras and repeats for the main score. The output also reports per-camera distances, their arithmetic mean, the worst camera and each repeat's pooled distance. Exact results may vary slightly across PyTorch builds and devices.

For a dependency-light protocol check, run `python -m unittest discover -s benchmark -p test_video.py`. The reference implementation was also checked on scene-0003 against the original evaluation. All six cameras' 96 scored real frames matched after common-FoV alignment. The first camera's 16 Inception vectors and I3D logits matched the reference features on an A100. The 96 aligned RGB frames of a native prediction also matched the original crop pipeline.
