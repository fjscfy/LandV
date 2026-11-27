"""Raster and geometry conditions in LandV's native camera and LiDAR grids."""

import cv2
import numpy as np

VIEWS = (
    "CAM_FRONT_LEFT",
    "CAM_FRONT",
    "CAM_FRONT_RIGHT",
    "CAM_BACK_RIGHT",
    "CAM_BACK",
    "CAM_BACK_LEFT",
)
CLASSES = (
    "car",
    "truck",
    "construction_vehicle",
    "bus",
    "trailer",
    "barrier",
    "motorcycle",
    "bicycle",
    "pedestrian",
    "traffic_cone",
)
LAYERS = (
    "drivable_area",
    "ped_crossing",
    "walkway",
    "stop_line",
    "carpark_area",
    "road_divider",
    "lane_divider",
    "road_block",
)
H, W = 480, 832

# [width, length, height] axes, as used by the geometric-center box encoder.
VIDEO_CORNERS = (
    np.array(
        [
            [-1, -1, -1],
            [-1, 1, -1],
            [1, 1, -1],
            [1, -1, -1],
            [-1, -1, 1],
            [-1, 1, 1],
            [1, 1, 1],
            [1, -1, 1],
        ]
    )
    / 2
)
LIDAR_ORDER = [0, 4, 5, 1, 3, 7, 6, 2]


def transformed(points, pose):
    return points @ pose[:3, :3].T + pose[:3, 3]


def camera_rays(intrinsic, stride):
    y, x = np.mgrid[: H // stride, : W // stride]
    pix = np.stack(((x + 0.5) * stride, (y + 0.5) * stride, np.ones_like(x)), -1)
    direction = pix @ np.linalg.inv(intrinsic).T
    return direction / np.linalg.norm(direction, axis=-1, keepdims=True)


def lidar_rays(beam):
    theta = beam[:, None]
    phi = -np.pi + (np.arange(1024) + 0.5) * (2 * np.pi / 1024)
    return np.stack(
        (
            np.cos(theta) * np.cos(phi),
            np.cos(theta) * np.sin(phi),
            np.broadcast_to(np.sin(theta), (32, 1024)),
        ),
        -1,
    )


def first_range(path):
    cloud = np.fromfile(path, np.float32).reshape(-1, 5)
    xyz, ring = cloud[:, :3].astype(np.float64), cloud[:, 4]
    radius = np.linalg.norm(xyz, axis=1)
    valid = np.isfinite(radius) & (radius >= 0.5) & (radius <= 120)
    valid &= (ring == np.floor(ring)) & (ring >= 0) & (ring < 32)
    xyz, radius = xyz[valid], radius[valid]
    col = ((np.arctan2(xyz[:, 1], xyz[:, 0]) + np.pi) % (2 * np.pi) * 1024 / (2 * np.pi)).astype(
        int
    )
    depth = np.full((32, 1024), np.inf, np.float32)
    np.minimum.at(depth, (ring[valid].astype(int), col), radius)
    mask = np.isfinite(depth)
    depth[~mask] = 0
    return depth, mask


def plucker(local_rays, sensor_to_anchor, lidar=False):
    direction = local_rays @ sensor_to_anchor[:3, :3].T
    moment = np.cross(sensor_to_anchor[:3, 3] / 50, direction)
    channels = [direction, moment]
    if lidar:
        channels.append(np.zeros_like(direction[..., :1]))
    return np.concatenate(channels, -1).transpose(2, 0, 1).astype(np.float32)


def ground_map(mask, center, sensor_pose, local_rays, camera):
    direction = local_rays @ sensor_pose[:3, :3].T
    dz = direction[..., 2]
    distance = -sensor_pose[2, 3] / np.where(abs(dz) > 1e-8, dz, 1.0)
    xy = (sensor_pose[:2, 3] + distance[..., None] * direction[..., :2] - center + 100) / 0.1 - 0.5
    support = (distance > 0) & (distance <= 80) & (abs(dz) > 1e-8)
    if not camera:
        support &= ((xy >= 0) & (xy < mask.shape[-1])).all(-1)
    xy = xy.astype(np.float32)
    channels = []
    for layer in mask:
        method = cv2.INTER_LINEAR if camera else cv2.INTER_NEAREST
        grid = cv2.remap(layer, xy, None, method) * support
        if camera:
            grid = cv2.resize(grid, (W // 8, H // 8), interpolation=cv2.INTER_AREA)
        channels.append(grid)
    if not camera:
        channels.append(support)
    return np.asarray(channels, dtype=np.float32)


def camera_objects(boxes, inverse_pose, k, frame, tokens):
    # Rasterize at 4x the latent grid and area-downsample. Nearest box wins.
    hs, ws = H // 2, W // 2
    label_grid = np.full((hs, ws), -1, np.int16)
    nearest = np.full((hs, ws), np.inf, np.float32)
    canvas = np.float32([[0, 0], [W, 0], [W, H], [0, H]])
    for corners, size, category, track, num_points in boxes:
        if num_points < 1:
            continue
        xyz = transformed(corners, inverse_pose)
        positive = xyz[:, 2] > 1e-5
        if positive.sum() < 3:
            continue
        hom = xyz @ k.T
        uv = hom[:, :2] / np.maximum(xyz[:, 2:3], 1e-5)
        hull = cv2.convexHull(uv[positive].astype(np.float32))
        area, _ = cv2.intersectConvexConvex(hull, canvas)
        if not area > 0:
            continue
        points = np.rint(uv[positive] * 0.5).clip(-1000000, 1000000).astype(np.int32)
        coverage = np.zeros((hs, ws), np.uint8)
        cv2.fillConvexPoly(coverage, cv2.convexHull(points), 1)
        depth = xyz[positive, 2].min()
        replace = (coverage > 0) & (nearest > depth)
        label_grid[replace] = category
        nearest[replace] = depth
        heading = xyz[3] - xyz[0]
        yaw = np.arctan2(heading[0], heading[2])
        geometry = np.r_[
            xyz.ravel() / 50,
            (uv / [W, H]).clip(-4, 4).ravel(),
            size / 10,
            np.sin(yaw),
            np.cos(yaw),
            frame / 16,
        ]
        tokens.append((geometry, category, track, frame))
    masks = [(label_grid == cls).astype(np.float32) for cls in range(len(CLASSES))]
    masks.append(np.reciprocal(nearest))
    return np.stack([cv2.resize(m, (W // 8, H // 8), interpolation=cv2.INTER_AREA) for m in masks])


def lidar_objects(boxes, inverse_pose, rays, frame, t, tokens):
    shape = rays.shape[:2]
    nearest = np.full(shape, np.inf)
    cats = np.full(shape, -1)
    for corners, size, category, track, _ in boxes:
        c = transformed(corners[LIDAR_ORDER], inverse_pose)
        edges = c[[4, 3, 1]] - c[0]
        lengths = np.linalg.norm(edges, axis=1)
        basis = np.linalg.inv(edges / lengths[:, None])
        origin = -c.mean(0) @ basis
        direction = rays @ basis
        # Slab intersection, including rays parallel to an in-bounds face.
        parallel = abs(direction) < 1e-10
        safe = np.where(parallel, 1.0, direction)
        t1 = (-lengths / 2 - origin) / safe
        t2 = (lengths / 2 - origin) / safe
        entry = np.maximum(0, np.where(parallel, -np.inf, np.minimum(t1, t2)).max(-1))
        exit_ = np.where(parallel, np.inf, np.maximum(t1, t2)).min(-1)
        hit = ~(parallel & (abs(origin) > lengths / 2)).any(-1)
        hit &= (entry <= exit_) & (entry >= 0.5) & (entry <= 120) & (entry < nearest)
        nearest[hit], cats[hit] = entry[hit], category
        yaw = np.arctan2(-edges[0, 1], edges[0, 0])
        geom = np.r_[c.ravel(), size, np.sin(yaw), np.cos(yaw), t]
        tokens.append((geom, category, track, frame))
    hit = np.isfinite(nearest)
    result = np.zeros((12, *shape), np.float32)
    result[0, hit] = 2 * np.log(nearest[hit] / 0.5) / np.log(120 / 0.5) - 1
    for cls in range(len(CLASSES)):
        result[cls + 1] = cats == cls
    result[-1] = hit
    return result


def fold(frames):
    # Frame zero fills four slots; later frames form four consecutive groups of four.
    frames = np.asarray(frames)
    _, c, h, w = frames.shape
    padded = np.concatenate([np.repeat(frames[:1], 3, axis=0), frames])
    return padded.reshape(5, 4, c, h, w).transpose(2, 1, 0, 3, 4).reshape(4 * c, 5, h, w)


def batch_boxes(rows, dim, references, times=None):
    count = max(1, max(map(len, rows)))
    shape = (len(rows), count)
    out = {k: np.zeros(shape, np.int64) for k in ("classes", "instances", "frames")}
    out["geometry"] = np.zeros((*shape, dim), np.float32)
    out["valid"] = np.zeros(shape, bool)
    out["appearance"] = np.zeros((*shape, 384), np.float16)
    out["appearance_valid"] = np.zeros(shape, bool)
    for i, group in enumerate(rows):
        for j, (geom, cat, track, frame) in enumerate(group):
            out["geometry"][i, j] = geom
            out["classes"][i, j], out["instances"][i, j], out["frames"][i, j] = cat, track, frame
            out["valid"][i, j] = True
            if track in references:
                out["appearance"][i, j] = references[track]
                out["appearance_valid"][i, j] = True
    if times is None:
        out["present"] = np.ones(len(rows), bool)
    else:
        out["query_times"] = times[None]
        out["times"] = times[out["frames"]]
    return out
