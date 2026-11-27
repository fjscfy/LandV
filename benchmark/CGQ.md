# Cross-modal Geometric Quality

CGQ evaluates a pair of generated sensor streams against each other. Pi3X estimates depth from RGB, camera intrinsics and camera poses. The evaluator projects the corresponding LiDAR sweep into each camera and compares the nearest visible return's camera-space depth with the bilinearly sampled RGB depth. The main score uses a strict ratio threshold of 1.25. Results are fractions: multiply by 100 for the percentages in the paper.

### Run on your predictions

From the repository root, install the dependencies in a Python 3.10 or 3.11 environment. The requirements pin the public Pi3 source used by the evaluator. The first model run downloads the 5.44 GB Pi3X checkpoint and verifies its SHA-256. The original evaluation used CUDA 12.4, PyTorch 2.4.0, xFormers 0.0.27.post2 and bfloat16. [Pi3](https://github.com/yyfz/Pi3/tree/9fa3ddb3f8d53041f8b2738df404f62223bbaa7b) · [Pi3X checkpoint](https://huggingface.co/yyfz233/Pi3X/tree/bb1deea4d7423de5b30691739cb451a3f57dc1d5)

```sh
python -m pip install -r benchmark/requirements-cgq.txt
python benchmark/cgq.py --predictions predictions --out runs/cgq.json
```

Use the same native prediction archives as the other metrics. Each `<scene>_r<repeat>.npz` needs the RGB video and identity fields from the [video format](README.md), plus `depth_m` and `valid_mask` shaped `[17,32,1024]` and the 32-element `beam_elevation_rad` array. These fields hold the generated LiDAR ranges in metres, their validity masks and the vertical beam angles. The evaluator includes all four repeats per scene. It loads the [sensor calibration](data/cgq_calibration.json) and the [object panel](data/cgq_objects.json) from the repository. The camera poses already express the asynchronous sensor measurements in a shared world frame.

The same program evaluates synchronized real RGB and LiDAR from your nuScenes v1.0-trainval download. Set `--nuscenes` to the root containing both `samples/` and `sweeps/`. Use `--scene scene-0003` to check a single scene. You can specify an existing checkpoint with `--pi3x-weights /path/to/model.safetensors`.

```sh
python benchmark/cgq.py --nuscenes /data/nuscenes --scene scene-0003 --out runs/cgq-real-one.json
```

### Reuse depth maps

Add `--save-depths runs/depths` to save pose-aligned RGB depth maps during a model run. Reuse them with `--depths runs/depths`. This path needs only NumPy, SciPy and Pillow. It does not load PyTorch or download a model.

```sh
python benchmark/cgq.py --predictions predictions --depths runs/depths --out runs/cgq-cached.json
```

Supply one file per RGB clip, named `scene-XXXX_rR.npz` for predictions or `scene-XXXX.npz` for real images. A depth NPZ contains `rgb_depth_m` as floating-point camera-space Z in metres, with axes `[3,6,480,832]` and frame indices `[2,7,15]`. Metadata fields are `scene`, `frames`, `tokens` (the three selected frame tokens), `camera_names` and, for predictions, `repeat` and `seed`. Archives created by `--save-depths` also store a hash of the scored RGB frames, which is verified on reuse. The evaluator also accepts a bare NPY array with the same filename stem and tensor layout. For NPY input, the caller must ensure the depth map came from the matching clip.

### Score aggregation

Each scene/repeat contributes 18 RGB images from three times and six cameras. Pi3X processes the 18 views together with calibrated camera rays and poses. A camera-center similarity alignment recovers the metric depth scale. LiDAR enters only after depth estimation. Full-cohort evaluation contains 10,800 generated camera frames across 600 clips.

Global CGQ keeps visible returns with camera Z strictly between 0.5 and 60 metres and excludes a 42-pixel horizontal margin. It averages valid image agreement rates within clips, then averages per scene across the fixed four repeats, and finally across scenes. Object CGQ uses the fixed panel of 2,728 object frames with representative camera views. The scorer resolves full-cloud per-pixel occlusion before filtering points by each object's physical 3D box, preserves the panel's frozen bilinear support and independently counts empty boxes for each generation. Every supported object-frame/repeat contributes one vote. An invalid RGB depth on such support counts as disagreement. The JSON includes support counts and the stricter 1.15 threshold alongside the two headline scores.

On real nuScenes data across all 150 windows, the reference is **80.36% Global** and **72.24% Object** at δ1.25. A regression using the original RGB-derived depths reproduced support counts and agreement rates for all 2,700 images and 2,728 candidate object frames, of which 2,593 had LiDAR support. The single-scene command above gives 88.93% Global and 74.82% Object on scene-0003 with the reference Pi3X setup.
