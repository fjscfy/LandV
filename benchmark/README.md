# LandV-Bench

## Evaluate

Run from the repository root with Python 3.10, a bfloat16-capable CUDA GPU and the nuScenes v1.0-trainval camera and LiDAR files. The data root must contain `samples/` and `sweeps/`. [nuScenes downloads](https://www.nuscenes.org/download)

```bash
bash benchmark/install.sh
python benchmark/evaluate.py --nuscenes /data/nuscenes --predictions predictions
```

Open `runs/scores.json` for the headline `scores` and per-metric `details`. Use `--metrics video` for FID/FVD alone and `bash benchmark/install.sh video` for its dependencies. The first video run builds `video-reference.npz` alongside the report. Pass `--reference` to reuse it across output directories.

| Group | Scores | Protocol |
| --- | --- | --- |
| `video` | FID ↓, FVD ↓ | Inception frame features and I3D clip features, pooled across six aligned views and four repeats. The report also includes per-camera and repeat-level results. [Published scores](data/landv_video_scores.json) |
| `lidar` | MMD² × 10,000 ↓, JSD ↓ | Compare BEV occupancy histograms of generated and real LiDAR sweeps. Gaussian kernel bandwidth 0.5. |
| `cgq` | Global CGQ ↑, Object CGQ ↑ (%) | Compare Pi3X depth from RGB with projected LiDAR at frames 2, 7 and 15. Headline scores use δ < 1.25 for the scene and for annotated objects. |
| `ocpr` | OCPR ↑ (%) | Qwen3.5-9B checks recognition in both crops and appearance consistency in both orders. Each passing pair counts once. |

### Optional downstream task · 3D reconstruction

Fit SplatAD to generated RGB or RGB + LiDAR and render held-out real sensor poses on the original trajectory. The task uses its own 150 windows. Use the reconstruction environment and generate predictions for those windows before running the example below. [Setup, frozen windows and reference results](reconstruction/)

```bash
python benchmark/evaluate.py --metrics reconstruction --nuscenes /data/nuscenes \
    --predictions predictions/gs150 --reconstruction-scene scene-0003 --out runs/gs-example.json
```

Omit `--reconstruction-scene` to score all 150 scenes. Per-fit metrics are stored under `gs-fits/` beside the report and reused when inputs match. [Published per-scene scores](reconstruction/data/per_scene.csv)

## Prediction format

Generate the [two sets of predictions](../inference/README.md#benchmark-predictions) or export one NumPy archive per window and repeat in this layout.

```text
predictions/
  val150/<scene>_r<repeat>.npz
  ocpr/<scene>_<first-token>_r0.npz
```

`val150/` contains 150 validation scenes with four rollouts each. OCPR uses 150 pairs from 148 separately selected windows. The manifests provide the exact frame IDs, seeds, file paths and calibrations. For existing flat directories, pass the main directory to `--predictions` and the OCPR directory to `--ocpr-predictions`. [Manifests](data)

| NPZ field | Contents |
| --- | --- |
| `scene`, `tokens`, `camera_names` | Scene name, 17 chronological frame tokens, six camera names in front-left, front, front-right, back-right, back, back-left order. Use nuScenes names such as `CAM_FRONT_LEFT`. |
| `repeat`, `seed` | Integer repeat index and the registered noise seed from the window or seed table. |
| `video` | RGB bytes in native LandV geometry, shaped `[17,6,3,480,832]`. Frame 0 is the conditioning frame. |
| `depth_m`, `valid_mask`, `beam_elevation_rad` | LiDAR radial ranges in metres and valid returns, both `[17,32,1024]`, plus 32 beam elevations in radians. |

## Metric-specific options

For local model weights or saved RGB depth maps, see `python benchmark/evaluate.py --help`. The individual scorers also support protocol checks and diagnostic subsets.

| Scorer | Additional options |
| --- | --- |
| [Video](video.py) | `check` validates predictions. `--geometry raw` accepts original 900 × 1600 RGB and `--geometry aligned` accepts common-FoV 224 × 400 RGB. [Crop and camera conventions](video_protocol.py) |
| [LiDAR](lidar.py) | `--scene scene-0003` scores all four repeats for one scene. |
| [CGQ](cgq.py) | `--nuscenes` evaluates real images and sweeps. `--save-depths` stores RGB-derived metric depth for reuse with `--depths`. |
| [OCPR](ocpr.py) | `--nuscenes` evaluates real image pairs. `--limit N` scores the first N pairs. |
