"""Train independent SplatAD scenes. The video-only path never opens range_train."""

import copy
import hashlib
import json
import random

import numpy as np
import torch
from nerfstudio.configs.method_configs import method_configs
from nerfstudio.cameras.cameras import Cameras
from nerfstudio.cameras.lidars import Lidars
from nerfstudio.data.scene_box import SceneBox
from nerfstudio.data.datamanagers.full_images_lidar_datamanager import get_lidar_elevation_boundaries
from nerfstudio.engine.optimizers import Optimizers


def tensor(x):
    return torch.as_tensor(x, dtype=torch.float32)


def camera(K, P, t, k):
    # Input camera poses follow OpenCV. Nerfstudio expects OpenGL.
    pose = P.copy()
    pose[:3, 1:3] *= -1
    return Cameras(
        camera_to_worlds=tensor(pose[None, :3]),
        fx=float(K[0, 0]),
        fy=float(K[1, 1]),
        cx=float(K[0, 2]),
        cy=float(K[1, 2]),
        width=416,
        height=240,
        times=tensor([[t]]),
        metadata={"sensor_idxs": torch.tensor([[k]])},
    ).to("cuda")


def scan(depth, valid, P, t, beam):
    order = np.argsort(beam)
    elevation = tensor(beam[order]).cuda()
    sensor = Lidars(
        lidar_to_worlds=tensor(P[None, :3]),
        times=tensor([[t]]),
        metadata={"sensor_idxs": torch.tensor([[6]])},
    ).to("cuda")
    raster = torch.zeros((1, 32, 1024, 5), device="cuda")
    raster[..., 0] = (torch.arange(1024, device="cuda") + 0.5) * (360 / 1024) - 180
    raster[..., 1] = elevation[:, None]
    keep = valid.astype(bool) & np.isfinite(depth) & (depth >= 4.0) & (depth <= 80.0)
    raster[0, :, :, 2] = tensor(np.where(keep, depth, 0)[order]).cuda()
    sensor.metadata.update(
        raster_pts=raster,
        azimuth_resolution=360 / 1024,
        elevation_boundaries=get_lidar_elevation_boundaries(elevation),
    )
    return sensor, torch.as_tensor(keep[order], device="cuda")[None]


def get_scans(f, poses, times):
    return [scan(d, m, p, t, f["beam"]) for d, m, p, t in zip(f["depth"], f["valid"], poses, times)]


def fit(scene, source, modality, inputs, dest, tokens, identity):
    steps = 4000
    dest.mkdir(exist_ok=True, parents=True)
    random.seed(19)
    np.random.seed(19)
    torch.manual_seed(19)
    rng = np.random.default_rng(19)
    with np.load(inputs / "rgb_train.npz") as f:
        images = torch.from_numpy(f["images"]).cuda()
        P, K, times = f["P"], f["K"], f["times"]
        frames = len(times)
        cams = [camera(K[j, k], P[j, k], times[j], k) for j in range(frames) for k in range(6)]
        seed = tuple(tensor(f[k]) for k in ("pts", "colors", "seed_times"))
    rgb_hash = hashlib.sha256(images.cpu().numpy().tobytes()).hexdigest()
    actors = []
    for tr in json.loads((inputs / "actors.json").read_text()):
        poses = torch.eye(4).repeat(frames, 1, 1)
        poses[:, :3, 3] = tensor(tr["centers"])
        actors.append(
            dict(
                dims=tensor(tr["dims"]),
                poses=poses,
                timestamps=tensor(times),
                symmetric=False,
                deformable=False,
                linear_velocities_global=tensor(tr["vel"]).repeat(frames, 1),
                angular_velocities_local=torch.zeros(frames, 3),
            )
        )
    cfg = copy.deepcopy(method_configs["splatad"])
    mc = cfg.pipeline.model
    if len(actors) < 2:
        from small_actors import SmallActorSplatAD, SingleActorTracks

        if len(actors) == 1:
            mc.dynamic_actors._target = SingleActorTracks
        mc._target = SmallActorSplatAD
    mc.n_far_points = 9000
    mc.max_num_seed_points = 70000
    mc.min_points_per_actor = 128
    mc.mcmc_cap_max = 120000
    mc.max_steps = steps
    mc.warmup_length = 200
    mc.stop_split_at = 3200
    mc.num_downscales = 0
    mc.verbose = False
    mc.actor_flip_probability = 0
    mc.flip_actors_at_init = False
    mc.compensate_rs_camera = False
    mc.compensate_rs_lidar = False
    mc.camera_velocity_optimizer.enabled = False
    model = mc.setup(
        scene_box=SceneBox(aabb=tensor([[-60, -60, -12], [60, 60, 18]])),
        num_train_data=len(cams),
        metadata={
            "trajectories": actors,
            "sensor_idx_to_name": dict(enumerate(["FL", "F", "FR", "BR", "B", "BL", "LIDAR"])),
        },
        seed_points=seed,
    ).cuda()
    initial_hash = hashlib.sha256(model.means.detach().cpu().numpy().tobytes()).hexdigest()
    for setting in cfg.optimizers.values():
        scheduler = setting["scheduler"]
        if scheduler is not None:
            scheduler.max_steps = steps
            if hasattr(scheduler, "warmup_steps"):
                scheduler.warmup_steps = min(150, scheduler.warmup_steps)
    opts = Optimizers(cfg.optimizers, model.get_param_groups())
    scans = []
    if modality == "rgb_range":
        with np.load(inputs / "range_train.npz") as f:
            scans = get_scans(f, f["P"], f["times"])
        assert len(scans) == frames and all(bool(m.any()) for _, m in scans)
    rgb_order = np.concatenate([rng.permutation(len(cams)) for _ in range(steps // len(cams) + 1)])[:steps]
    lidar_order = np.concatenate([rng.permutation(frames) for _ in range(steps // frames + 1)])
    used = 0
    print("READY", scene, source, modality, frames, len(actors), initial_hash, flush=True)
    for idx, i in enumerate(rgb_order):
        model.step_cb(opts, idx)
        for opt in opts.optimizers.values():
            opt.zero_grad(set_to_none=True)
        out = model.get_camera_outputs(cams[i])
        base = model.get_loss_dict(out, {"image": images[i // 6, i % 6]})
        value = sum(base.values())
        if scans and idx % 4 == 3:
            saved_info, saved_size = model.info, model.last_size
            with torch.random.fork_rng(devices=[0]):
                sensor, mask = scans[lidar_order[used]]
                rend = model.get_lidar_outputs(sensor)
            model.info, model.last_size = saved_info, saved_size
            error = (
                rend["depth"].reshape(mask.shape)[mask] - sensor.metadata["raster_pts"][..., 2][mask]
            ).abs()
            inlier = error < torch.quantile(error.detach(), mc.depth_loss_quantile_threshold)
            value = (
                value
                + mc.depth_lambda * (error * inlier).mean()
                + mc.line_of_sight_lambda
                * (rend["alpha_sum_until_points"].reshape(mask.shape)[mask] * inlier).mean()
            )
            used += 1
        if idx % 250 == 0:
            assert torch.isfinite(value)
            print("STEP", idx, round(float(value.detach()), 4), flush=True)
        value.backward()
        opts.optimizer_step_all()
        for scheduler in opts.schedulers.values():
            scheduler.step()
        model.step_post_backward(idx)
    assert used == (steps // 4 if scans else 0)

    from scoring import score

    manifest = dict(
        scene=scene,
        route=source,
        source=source,
        modality=modality,
        inputs=modality,
        tokens=tokens,
        identity=identity,
        step=steps,
        rgb_updates=steps,
        range_updates=used,
        frames=frames,
        actors=len(actors),
        init_hash=initial_hash,
        rgb_hash=rgb_hash,
        rgb_order_hash=hashlib.sha256(rgb_order.tobytes()).hexdigest(),
    )
    return score(model, inputs.parent, dest, get_scans, camera, manifest)
