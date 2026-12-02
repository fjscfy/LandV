"""Score all arms against one shared set of observed camera images and lidar sweeps."""

import json
import numpy as np
import torch


@torch.inference_mode()
def score(model, scene_dir, dest, get_scans, camera, result):
    model.eval()
    images, scans = [], []
    with np.load(scene_dir / "eval.npz") as d:
        rgb, K, P, times = d["images"], d["K"], d["P"], d["times"]
        for j, frame in enumerate(d["frames"]):
            for k in range(6):
                end = int(d["back_bottom"][j]) if k == 4 else rgb.shape[2]
                pred = model.get_outputs_for_camera(camera(K[j, k], P[j, k], times[j], k))["rgb"]
                pred = pred[:end].clamp(0, 1).permute(2, 0, 1)[None].contiguous()
                gt = (
                    torch.from_numpy(rgb[j, k, :end]).cuda().float().permute(2, 0, 1)[None].contiguous() / 255
                )
                assert pred.shape == gt.shape
                model.psnr.reset()
                model.lpips.reset()
                images.append(
                    dict(
                        frame=int(frame),
                        camera=k,
                        psnr=float(model.psnr(gt, pred)),
                        ssim=float(model.ssim(gt, pred)),
                        lpips=float(model.lpips(gt, pred)),
                    )
                )
        for frame, (sensor, mask) in zip(d["frames"], get_scans(d, d["lidar_pose"], d["lidar_times"])):
            raster = sensor.metadata["raster_pts"]
            truth = raster[..., 2][mask].clone()
            az, el = raster[..., :2][mask].deg2rad().unbind(-1)
            rays = torch.stack((az.cos() * el.cos(), az.sin() * el.cos(), el.sin()), -1)
            raster[..., 2].fill_(40.0)
            rendered = model.get_lidar_outputs(sensor, return_points=True)
            median = rendered["median_depth"].reshape(mask.shape)[mask]
            cloud = rendered["points"].reshape(*mask.shape, 3)[mask]
            assert torch.allclose(cloud, rays * median[:, None], rtol=1e-5, atol=1e-4)
            scans.append(
                dict(
                    frame=int(frame),
                    returns=len(truth),
                    depth=float(model.median_l2(median, truth)),
                    cd=float(model.chamfer_distance(cloud, rays * truth[:, None])),
                    mae=float((median - truth).abs().mean()),
                )
            )
    result.update(images=images, scans=scans)
    path = dest / "metrics.json"
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(result, allow_nan=False))
    tmp.replace(path)
    return result
