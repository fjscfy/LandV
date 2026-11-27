# LandV inference

Generate a 17-frame clip at 12 Hz with six synchronized RGB views and one LiDAR range image per frame. The first camera images and LiDAR scan act as observations. A text prompt, camera and LiDAR geometry, road maps and 3D boxes condition the future 16 frames.

## Install

The reference setup uses Linux, Python 3.10, PyTorch 2.4 with CUDA 12.4, and an 80 GB NVIDIA A100. Run the commands below from the repository root.

```bash
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.4.0 --index-url https://download.pytorch.org/whl/cu124
python -m pip install -r inference/requirements.txt -r inference/requirements-prepare.txt
```

The sampler uses FlashAttention when installed and otherwise uses PyTorch scaled-dot-product attention. For the same kernel used in the reference comparison, install FlashAttention 2.6.3 with a matching CUDA toolkit.

```bash
python -m pip install packaging ninja wheel
python -m pip install flash-attn==2.6.3 --no-build-isolation
```

## Prepare a real condition clip

Download nuScenes and its map expansion into one data root, including camera images, LiDAR sweeps, metadata tables and `maps/expansion/`. The following example prepares a clip from nuScenes mini.

```bash
python inference/prepare.py --nuscenes /data/nuscenes --version v1.0-mini --scene scene-0061 \
  --output inputs/scene-0061.safetensors
```

To use the published benchmark's exact camera files, frame identifiers and LiDAR sweeps, prepare its trainval scenes with the protocol directory.

```bash
python inference/prepare.py --nuscenes /data/nuscenes --version v1.0-trainval --scene scene-0003 \
  --protocol-dir benchmark/data --output inputs/scene-0003.safetensors
```

The public preparer constructs conditions from nuScenes observations, map layers and interpolated annotations. It uses the model's learned unknown-appearance embedding for objects; a prepared input can also carry per-instance appearance features. For both commands, supply a text prompt when generating. [nuScenes downloads](https://www.nuscenes.org/download)

## Weights and first prediction

Supply a LandV model directory containing `model.safetensors` and its `config.json`, or pass a Hugging Face repository ID to `--model`. All joint model parameters are in the safetensors file. The tested checkpoint has SHA-256 `cae7e97bf850b870af5467d66ff5772b237f1013eccfd273536bf9e088b7269e`.

```bash
python inference/generate.py --model /path/to/LandV-weights --input inputs/scene-0061.safetensors \
  --prompt "Vehicles are moving along a city street in daylight." \
  --output-dir predictions --repeat 0 --seed 17
```

The command fetches the Wan VAE and, when a prompt is supplied, the Wan text encoder and tokenizer. For offline execution, set `--wan` to a directory containing `Wan2.1_VAE.pth`, `models_t5_umt5-xxl-enc-bf16.pth` and `google/umt5-xxl/`. If the condition file already contains the corresponding scene text embedding, omit `--prompt` and only the VAE is required. [Wan2.1-T2V-1.3B assets](https://huggingface.co/Wan-AI/Wan2.1-T2V-1.3B)

The defaults are 30 Euler updates, shift 5, CFG 1, and bfloat16 autocast with float32 parameters. For benchmark runs, use each scene's specified repeat and seed. The numerical seed is used directly. A repeat label selects the output filename. For a quick execution check, pass `--steps 2`.

## Generate benchmark predictions

The batch command prepares the selected nuScenes windows, picks the registered seeds, and writes the file layout consumed by the benchmark. Start with one scene and repeat, then remove the limit and repeat option for all 150 scenes and four repeats.

```bash
python inference/batch.py --nuscenes /data/nuscenes --model /path/to/LandV-weights \
  --limit 1 --repeat 0 --output-dir predictions
python inference/batch.py --nuscenes /data/nuscenes --model /path/to/LandV-weights \
  --output-dir predictions
```

For the object consistency benchmark, choose its retained windows. The batch command adds each window's first frame token to the filename so different windows from the same scene have distinct outputs.

```bash
python inference/batch.py --nuscenes /data/nuscenes --model /path/to/LandV-weights \
  --cases benchmark/data/ocpr_windows.json --output-dir ocpr-predictions
```

Both cohorts use the paper's frozen scene captions in [prompts.json](../benchmark/data/prompts.json). Override individual scenes or OCPR case IDs with `--prompts captions.json`. Add `--reference-features instances.safetensors` for per-instance appearance features. With `--inputs /path/to/inputs` in place of `--nuscenes`, use `<scene>.safetensors` for scene-start windows and `<scene>_<first-token>.safetensors` for OCPR.

The batch command re-encodes each caption with Wan umT5. In a check on scene-0003, the fresh bfloat16 embedding had cosine similarity 0.99970 with the one used during the original evaluation (maximum absolute difference 0.0215).

On a rerun the command checks existing output identities, array layouts, weights, condition tensors, text input, and sampling settings before skipping verified predictions. Changing any of these requires a different output directory.

## Condition format

The input uses safetensors and carries two metadata strings, `scene` and `tokens`. Encode `tokens` as a JSON array of 17 chronological frame identifiers. Use the same tokens for the evaluation ground truth. The six cameras are ordered front-left, front, front-right, back-right, back, back-left.

| Field | Shape | Meaning |
|---|---|---|
| `first_rgb` | `[6,480,832,3]` uint8 | Resized observed RGB camera images. |
| `first_depth_m`, `first_valid` | `[32,1024]` float32, bool | Observed LiDAR range in meters and valid returns. |
| `rig_intervals`, `beam_elevation_rad` | `[6,3]`, `[32]` | Horizontal camera azimuths at image left, optical axis and image right in LiDAR coordinates, and the elevation in radians of each LiDAR row. |
| `video.hdmap`, `video.plucker`, `video.box` | `[6,C,5,60,104]` | Temporally folded conditions. Channel counts are 32, 24 and 44 respectively. |
| `lidar.hdmap`, `lidar.plucker`, `lidar.box_raster` | `[1,C,17,32,1024]` | Sensor-native dense conditions. Channel counts are 4, 7 and 12 respectively. |
| `video_boxes.*`, `lidar_boxes.*` | Ragged boxes padded per clip | Geometry, class, instance, frame or time, validity and optional appearance embeddings. Video geometry has 46 values per box, LiDAR geometry has 30. |
| `context` (optional) | `[L,4096]`, `1 ≤ L ≤ 512` | Unpadded Wan umT5 scene embedding shared by both modalities. |
| `first_latent` (optional) | `[6,16,1,60,104]` | Wan VAE encoding of the six observed images. The CLI can compute this from `first_rgb`. |

## Output

The prediction is a compressed NumPy archive at `predictions/<scene>_r<repeat>.npz`. It contains:

- `video` as uint8 RGB in `[17,6,3,480,832]`. The reference image at index 0 is the VAE reconstruction. Frames 1–16 are predicted.
- `depth_m`, `valid_prob` and `valid_mask` in `[17,32,1024]`. Depth measures radial distance in each sweep's LiDAR frame. Invalid pixels carry zero depth. The valid threshold is 0.5. Index 0 reproduces the observed scan.
- `scene`, `repeat`, `seed`, `tokens`, `camera_names` and `beam_elevation_rad`. Column `j` has azimuth `-π + (j + 0.5) × 2π / 1024`.

## Verification

A two-step regression on nuScenes scene-0036 compared the release weights and standalone sampler with the original checkpoint and sampling code on an A100. With the same prepared input and seed, all RGB pixels, LiDAR depths, validity probabilities and masks matched exactly. A separate 30-step run encoded the observed images and text prompt at runtime. For the public preprocessing path, a frozen scene-0003 prediction passed the video and LiDAR readers, and a second window from that scene passed the OCPR reader.

The GPU checks used an existing Python environment with the listed dependency versions. A full installation into an empty environment has not been tested.

The inference sources use the license in [LICENSE](LICENSE). Third-party component details are listed in [NOTICE](NOTICE).
