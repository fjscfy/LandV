# LiDAR and object consistency

Run the following commands from the repository root. Raw nuScenes files should live under `/data/nuscenes/{samples,sweeps}`. The repository includes the evaluation windows, seeds, calibration and object pairs. Ground-truth images, point clouds and pretrained judge weights are obtained separately.

## LiDAR generation quality

Install NumPy and SciPy in a Python environment (the video evaluation environment already includes both). This command reads the original 32-beam nuScenes scans directly and evaluates the same 150 windows and four repeats as the video benchmark:

```bash
python benchmark/lidar.py --nuscenes /data/nuscenes --predictions predictions --out runs/lidar.json
```

Use `--scene scene-0003` to test one scene and its four predictions. Each prediction NPZ contains the scene, tokens, seed and repeat, plus `depth_m` (radial metres, 17×32×1024), `valid_mask` with the same dimensions, and the 32 ring angles `beam_elevation_rad`. The conditioning frame is excluded. Ground truth contributes 2,400 sweeps and generated clips contribute 9,600. The implementation pools binary voxel occupancy into 100×100 BEV histograms, reports biased Gaussian-kernel MMD² × 10,000 (bandwidth 0.5) and Jensen–Shannon distance. [LiDAR evaluation code](lidar.py)

## Object Consistency Pass Rate

OCPR has its own 148 windows from 86 scenes. Their 150 pairs comprise 50 cross-view, 50 cross-time and 50 joint pairs. Each entry in [ocpr_windows.json](data/ocpr_windows.json) supplies the 17 tokens, timestamps, and evaluation seed. [ocpr_pairs.json](data/ocpr_pairs.json) gives the two projected boxes, frame tokens and cameras. Use the OCPR sampling list when generating predictions.

Use a separate environment for the Qwen evaluator (Python 3.10 and a CUDA GPU with bfloat16 support).

```bash
python -m pip install -r benchmark/requirements-ocpr.txt
python benchmark/ocpr.py --predictions ocpr-predictions --out runs/ocpr.json
python benchmark/ocpr.py --nuscenes /data/nuscenes --limit 1 --out runs/ocpr-gt-smoke.json
```

The CLI loads the pinned Qwen3.5-9B revision from Hugging Face. For offline use, supply its local path with `--model`. Predictions use the same RGB tensor convention as the video benchmark. Store each OCPR window under `ocpr-predictions/<first-token>/<scene>_r0.npz` or `ocpr-predictions/<scene>_<first-token>_r0.npz`. This preserves distinct windows from the same scene. The default image geometry is LandV’s 832×480 native output; use `--help` to see the other supported image geometries.

The evaluator checks each crop separately, then compares both crop orders for recognized pairs. Only a positive decision in both orders counts as a pass. Reports include the individual decisions, the recognition rate, the conditional consistency rate and overall OCPR. A malformed judgment stops scoring so it cannot lower the pass rate silently.

To reproduce the ground-truth reference, drop `--limit 1` from the last command. On the 150 real-image pairs, 146 passed recognition and all 146 passed the consistency check in both orders, reproducing the paper’s **97.33% OCPR**.
