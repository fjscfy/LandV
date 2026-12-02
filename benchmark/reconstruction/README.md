# 3D reconstruction on LandV-Bench

How much 3D geometry can a driving world model's outputs recover? We fit [SplatAD](https://github.com/georghess/neurad-studio) to each generated clip twice, first with six-view RGB and then with the same RGB and its matching LiDAR. We render both fits at held-out sensor poses on the same trajectory and score them against real nuScenes images and scans.

## Reference results

| Source | SplatAD inputs | PSNR ↑ (dB) | SSIM ↑ | LPIPS ↓ | Depth ↓ (m²) | CD ↓ (m²) | Range MAE ↓ (m) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Real observations | RGB | 28.119 | 0.811 | 0.232 | 25.917 | 492.731 | 14.627 |
| UniScene | RGB | 18.347 | 0.528 | 0.522 | 40.146 | 343.925 | 14.600 |
| LandV | RGB | 23.620 | 0.692 | 0.315 | 27.809 | 459.443 | 14.520 |
| Real observations | RGB + LiDAR | 28.656 | 0.827 | 0.239 | 0.964 | 6.265 | 2.507 |
| UniScene | RGB + LiDAR | 18.425 | 0.536 | 0.538 | 4.397 | 16.575 | 5.438 |
| LandV | RGB + LiDAR | 23.723 | 0.699 | 0.327 | 2.164 | 8.936 | 3.288 |

Adding generated LiDAR reduced LandV's held-out range MAE by 77.4%. LandV and UniScene both improved in PSNR and SSIM, while LPIPS increased slightly for both. [Example renderings](https://landv-wm.github.io/#reconstruction)

Rebuild the table from the published [900 per-scene scores](data/per_scene.csv) on CPU with Python and NumPy. The command also reports paired LandV–UniScene differences with 95% bootstrap intervals over scenes.

```bash
python benchmark/reconstruction/summary.py --output runs/reconstruction-table.json
```

## Score predictions

Run from the repository root. Install the [LandV inference environment](../../inference/README.md#install) to generate clips, or supply existing [prediction archives](../README.md#prediction-format). The reconstruction split has its own [150 windows](data/windows.json) and one [seed](data/seed_table.json) per window. The published LandV run uses the first RGB and LiDAR observation, the original trajectory and no object appearance references.

```bash
python inference/batch.py --model feng8/LandV --nuscenes /data/nuscenes \
    --cases benchmark/reconstruction/data/windows.json --prompts benchmark/data/prompts.json \
    --repeat 0 --limit 1 --output-dir predictions/gs150
```

Install the reconstruction evaluator separately on Linux with Python 3.10, an NVIDIA GPU, a C++ compiler and the CUDA 12.4 toolkit (`nvcc` on `PATH`). Use the nuScenes v1.0-trainval metadata, camera JPGs and LiDAR sweeps. The installer creates `.venvs/reconstruction` and compiles the LiDAR-capable gsplat extension with the local CUDA toolkit. YOLOv8m and LPIPS weights download on first use. [nuScenes data](https://www.nuscenes.org/download)

```bash
bash benchmark/reconstruction/install.sh
python benchmark/evaluate.py --metrics reconstruction --nuscenes /data/nuscenes \
    --predictions predictions/gs150 --reconstruction-scene scene-0003 --out runs/gs-example.json
```

Omit `--limit 1` during generation and `--reconstruction-scene` during scoring to cover all 150 scenes. The evaluator reads `<scene>_r0.npz` files, saves per-fit observations in `runs/gs-fits/` and reuses matching completed fits. The report contains both sets of scores and their per-scene breakdown.

Use the underlying runner for an individual fit or the real-data reference. A method with only video can use `--inputs rgb`. For a different camera crop, include the actual per-frame `image_intrinsics` matrices with shape `[17,6,3,3]`. For scans at different acquisition poses, include both `lidar_to_world` matrices in global nuScenes coordinates and `lidar_timestamps_us`.

```bash
.venvs/reconstruction/bin/python benchmark/reconstruction/run.py --ground-truth \
    --nuscenes /data/nuscenes --scene scene-0003 --out runs/gs-real.json
.venvs/reconstruction/bin/python benchmark/reconstruction/run.py --source mymodel --inputs rgb \
    --nuscenes /data/nuscenes --predictions predictions/gs150 --scene scene-0003 --out runs/gs-rgb.json
```

## Protocol

- **Split.** Each of the 150 nuScenes validation scenes contributes one 17-timestamp window. We remove the conditioning frame and duplicate observations, then alternate the remaining timestamps between fitting and evaluation. Each source uses the same 1,157 fitting timestamps and 1,079 held-out timestamps (6,474 real images and 1,079 real scans).
- **Inputs.** Each source supplies one rollout per scene. LandV observes first-frame RGB and LiDAR. UniScene observes first-frame RGB and uses generated occupancy to drive both modalities. The real-observation rows fit the same renderer to measured data. All source images are mapped to a common field of view at 416 × 240 pixels.
- **Fitting.** Each pair of fits shares RGB frames, camera order, initial Gaussian positions and actor tracks estimated from the fitting images. Both run for 4,000 optimizer steps. The RGB + LiDAR fit adds a range loss every fourth step (1,000 times). Fresh GPU fits can vary with the detector and CUDA kernels.
- **Scoring.** PSNR, SSIM and LPIPS compare the renders with the held-out photos. Depth is the median squared range error per scan, CD is the bidirectional squared Chamfer distance, and range MAE is the mean absolute error over valid real returns at 4–80 m. We average within each scene first, then weight the 150 scenes equally.

The release includes the [camera paths](data/camera_files.json), [sweep paths](data/lidar_files.json) and [camera poses and intrinsics](data/camera_geometry.npz) for the frozen windows. To aggregate fresh fits, run `python benchmark/reconstruction/summary.py --runs runs/gs-fits`.

## Credits

We use the camera and LiDAR renderer from *SplatAD* (Hess et al., CVPR 2025), including its LiDAR-capable gsplat kernels. The zero- and single-actor handling in `small_actors.py` adapts the upstream model under Apache 2.0. [Paper](https://openaccess.thecvf.com/content/CVPR2025/papers/Hess_SplatAD_Real-Time_Lidar_and_Camera_Rendering_with_3D_Gaussian_Splatting_CVPR_2025_paper.pdf) · [Renderer](https://github.com/georghess/neurad-studio/tree/0d14d8e2a3d6c914b059823675748ec175a9ae88) · [CUDA kernels](https://github.com/carlinds/splatad/tree/6e31ad766d39e0c33f9034a2ed772d51364b2343) · [Apache 2.0](../../inference/landv/wan/LICENSE.txt)
