"""Flat two-stream block loop plus azimuth/time gather. No dense mask."""
from collections import defaultdict

import numpy as np
import torch


def latent_group(t):
    """Pixel frame -> (latent group, slot in the folded 4x channel block)."""
    return (0, 0) if t == 0 else (1 + (t - 1) // 4, (t - 1) % 4)

# Zero-based LiDAR block j pairs with video block 2j+1.
ENABLED = (1, 3, 5, 7, 9)
VIEW_ORDER = (
    "CAM_FRONT_LEFT", "CAM_FRONT", "CAM_FRONT_RIGHT",
    "CAM_BACK_RIGHT", "CAM_BACK", "CAM_BACK_LEFT",
)


def enabled_pairs(enabled=ENABLED):
    enabled = tuple(enabled)
    if list(enabled) != sorted(enabled):
        raise ValueError(f"ENABLED must be increasing, got {enabled}")
    return tuple((2 * j + 1, j) for j in enabled)


def run_joint(x_v, x_l, run_video, run_lidar, to_video, to_lidar,
              buckets_v2l, buckets_l2v, n_video=30, n_lidar=10, enabled=ENABLED,
              cross_pairs=None, layer_pairs=None):
    """Run every block in order. At a pair, both residuals read the pre-update states.

    to_video[k](h_v, h_l, buckets) is v<-l. to_lidar[k](h_l, h_v, buckets) is l<-v.
    """
    selected = enabled_pairs(enabled) if layer_pairs is None else tuple(layer_pairs)
    if (any(not (0 <= v < n_video and 0 <= l < n_lidar) for v, l in selected)
            or any(v1 >= v2 or l1 >= l2 for (v1, l1), (v2, l2) in zip(selected, selected[1:]))):
        raise ValueError(f"invalid joint layer pairs: {selected}")
    pairs = {video: (k, lidar) for k, (video, lidar) in enumerate(selected)}
    video_i = lidar_i = 0
    while video_i < n_video or lidar_i < n_lidar:
        if video_i in pairs:
            k, lidar_block = pairs[video_i]
            while lidar_i < lidar_block:
                x_l = run_lidar(lidar_i, x_l)
                lidar_i += 1
            h_v = run_video(video_i, x_v)
            h_l = run_lidar(lidar_block, x_l)
            # Both modules see h_*, not the other direction's updated residual.
            if cross_pairs is not None:
                residual_v, residual_l = cross_pairs[k](h_v, h_l, buckets_v2l, buckets_l2v)
            else:
                residual_v = to_video[k](h_v, h_l, buckets_v2l)
                residual_l = to_lidar[k](h_l, h_v, buckets_l2v)
            x_v = h_v + residual_v
            x_l = h_l + residual_l
            video_i += 1
            lidar_i = lidar_block + 1
        elif video_i < n_video:
            x_v = run_video(video_i, x_v)
            video_i += 1
        else:
            x_l = run_lidar(lidar_i, x_l)
            lidar_i += 1
    return x_v, x_l


def _wrap(angle):
    return (angle + np.pi) % (2 * np.pi) - np.pi


def _in_fov(phi, left, right, center):
    delta = _wrap(phi - center)
    lo = min(_wrap(left - center), _wrap(right - center))
    hi = max(_wrap(left - center), _wrap(right - center))
    return lo <= delta <= hi


def view_azimuths(camera2lidar, intrinsics, width):
    """Image-left, optical-axis, image-right azimuth in the lidar frame. One entry per view."""
    out = []
    for pose, matrix in zip(camera2lidar, intrinsics):
        rotation = np.asarray(pose, np.float64)[:3, :3]
        k_inv = np.linalg.inv(np.asarray(matrix, np.float64)[:3, :3])
        cy = matrix[1, 2]

        def phi_at(u, _rotation=rotation, _k_inv=k_inv, _cy=cy):
            ray = _rotation @ (_k_inv @ np.array([u, _cy, 1.0]))
            return float(np.arctan2(ray[1], ray[0]))

        out.append((phi_at(0.0), phi_at(matrix[0, 2]), phi_at(width - 1.0)))
    return out


def assign_views(intervals, n_az=128, bins_per=8):
    """Azimuth patch -> view ids. A patch hits a view if any of its bin centers is in FOV."""
    n_bins = n_az * bins_per
    columns = np.arange(n_az)[:, None] * bins_per + np.arange(bins_per)[None, :]
    phis = -np.pi + (columns + 0.5) * (2 * np.pi / n_bins)
    assigned = []
    for patch in range(n_az):
        hits = tuple(
            view for view, (left, center, right) in enumerate(intervals)
            if any(_in_fov(phi, left, right, center) for phi in phis[patch]))
        if not hits:
            raise AssertionError(f"empty azimuth patch {patch}")
        assigned.append(hits)
    return assigned


def _lidar_group_frames(g, n_raw_frames):
    # patch (2,2,8): raw frame 0 alone, then pairs (1,2) ... (15,16).
    if g == 0:
        return [0]
    lo = 2 * g - 1
    return [t for t in range(lo, min(lo + 2, n_raw_frames))]


def _lidar_group_video_window(g, n_raw_frames, n_vid_groups, delta_g):
    """Video groups a LiDAR group attends to: union of the ±delta_g video-group
    windows of its raw frames. The old 17-frame code applied the same rule with
    one raw frame per token."""
    vids = set()
    for t in _lidar_group_frames(g, n_raw_frames):
        vg = latent_group(t)[0]
        vids.update(range(vg - delta_g, vg + delta_g + 1))
    return tuple(sorted(i for i in vids if 0 <= i < n_vid_groups))


def build_buckets(view_sets, n_elev=16, n_raw_frames=17, n_vid_groups=5,
                  n_lid_groups=9, spatial=1560, delta_g=1):
    """Return (v<-l buckets, l<-v buckets). Each bucket is (q_index, kv_index).

    Video layout is (view, group, spatial). LiDAR layout with patch (2,2,8) is
    (group, elev, azimuth): 9 temporal groups vs 5 video latent groups, aligned
    through the raw frames each group carries.
    """
    n_az = len(view_sets)
    n_views = max(view for views in view_sets for view in views) + 1
    l2v = [_lidar_group_video_window(g, n_raw_frames, n_vid_groups, delta_g)
           for g in range(n_lid_groups)]
    v2l = [tuple(g for g in range(n_lid_groups) if vg in l2v[g])
           for vg in range(n_vid_groups)]
    az_groups = defaultdict(list)
    for azimuth, views in enumerate(view_sets):
        az_groups[tuple(views)].append(azimuth)

    to_lidar = []
    for views, azimuths in az_groups.items():
        for g in range(n_lid_groups):
            query, key = [], []
            for elev in range(n_elev):
                for azimuth in azimuths:
                    query.append((g * n_elev + elev) * n_az + azimuth)
            for view in views:
                for vg in l2v[g]:
                    base = (view * n_vid_groups + vg) * spatial
                    key.extend(range(base, base + spatial))
            to_lidar.append((query, key))

    to_video = []
    for view in range(n_views):
        for vg in range(n_vid_groups):
            base = (view * n_vid_groups + vg) * spatial
            query = list(range(base, base + spatial))
            key = []
            for g in v2l[vg]:
                for elev in range(n_elev):
                    for azimuth, views in enumerate(view_sets):
                        if view in views:
                            key.append((g * n_elev + elev) * n_az + azimuth)
            if not key:
                raise AssertionError(f"empty v<-l bucket view={view} vg={vg}")
            to_video.append((query, key))

    n_lidar = n_lid_groups * n_elev * n_az
    n_video = n_views * n_vid_groups * spatial
    _partition(to_lidar, n_lidar, "lidar")
    _partition(to_video, n_video, "video")
    return _as_pairs(to_video), _as_pairs(to_lidar)


def _as_pairs(grouped):
    return [(torch.as_tensor(q, dtype=torch.long), torch.as_tensor(kv, dtype=torch.long))
            for q, kv in grouped]


def _partition(buckets, n_tokens, name):
    seen = np.concatenate([np.asarray(query) for query, _ in buckets])
    if seen.shape[0] != n_tokens or len(np.unique(seen)) != n_tokens:
        raise AssertionError(f"{name} gather does not partition {n_tokens} tokens")
