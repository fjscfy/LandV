"""Initialize Gaussian positions and actor tracks from training cameras alone."""

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment


def rgb_structure(images, K, P, times, cal_height, detector):
    """Use only training RGB and calibration to seed geometry and rigid actor tracks."""
    rng = np.random.default_rng(19)
    sift = cv2.SIFT_create(nfeatures=1300)
    matcher = cv2.BFMatcher(cv2.NORM_L2)
    pts = []
    colors = []
    seed_times = []

    def add(x, c, t):
        pts.append(x)
        colors.append(c)
        seed_times.append(np.full(len(x), t))

    n = len(images)
    for cam in range(6):
        features = [sift.detectAndCompute(im, None) for im in images[:, cam]]
        for a in range(n):
            for b in (a + 2, a + 5):
                if b >= n:
                    continue
                ka, da = features[a]
                kb, db = features[b]
                if da is None or db is None or len(db) < 2:
                    continue
                good = [m for m, nxt in matcher.knnMatch(da, db, k=2) if m.distance < 0.73 * nxt.distance]
                if len(good) < 8:
                    continue
                x, y = [
                    np.array(v).T
                    for v in ([ka[m.queryIdx].pt for m in good], [kb[m.trainIdx].pt for m in good])
                ]
                proj = [K[i, cam] @ np.linalg.inv(P[i, cam])[:3] for i in [a, b]]
                h = cv2.triangulatePoints(*proj, x, y)
                with np.errstate(divide="ignore", invalid="ignore"):
                    X = h / h[3]
                    z, w = [q @ X for q in proj]
                    err = np.maximum(
                        np.linalg.norm(z[:2] / z[2] - x, axis=0), np.linalg.norm(w[:2] / w[2] - y, axis=0)
                    )
                    baseline = np.linalg.norm(P[a, cam, :3, 3] - P[b, cam, :3, 3])
                    good = (
                        (z[2] > 1.5)
                        & (w[2] > 1.5)
                        & (z[2] < 90)
                        & (w[2] < 90)
                        & (err < 1.5)
                        & (baseline / np.maximum(z[2], 1) > 0.009)
                    )
                u, v = x[:, good].astype(int)
                add(X[:3, good].T, images[a, cam, v, u], times[a])
        # RGB-seeded rays also cover skies and low-texture surfaces.
        for a in range(0, n, 2):
            im = images[a, cam]
            h, w = im.shape[:2]
            u = rng.integers(w, size=500)
            v = rng.integers(h, size=500)
            dep = np.exp(rng.uniform(np.log(2.5), np.log(85), len(u)))
            xyz = (np.c_[u, v, np.ones(len(u))] @ np.linalg.inv(K[a, cam]).T * dep[:, None]) @ P[
                a, cam, :3, :3
            ].T + P[a, cam, :3, 3]
            add(xyz, im[v, u], times[a])
    # Image detections locate potential actors. Back-project box bottoms onto
    # the calibrated ground plane, then associate detections in world coordinates.
    dimensions = {
        0: [0.8, 0.8, 1.75],
        1: [1.9, 0.8, 1.6],
        2: [4.4, 1.9, 1.6],
        3: [2, 0.9, 1.6],
        5: [10, 2.7, 3.3],
        7: [8, 2.6, 3.1],
    }
    tracks = []
    for a in range(n):
        det = detector.predict(
            [np.ascontiguousarray(im[:, :, ::-1]) for im in images[a]],
            imgsz=416,
            classes=list(dimensions),
            conf=0.38,
            verbose=False,
            device=0,
        )
        found = []
        for cam, r in enumerate(det):
            for box, cls in zip(r.boxes.xyxy.cpu().numpy(), r.boxes.cls.cpu().numpy().astype(int)):
                x1, y1, x2, y2 = box
                if y2 >= images.shape[2] - 2:
                    continue
                ray = P[a, cam, :3, :3] @ np.linalg.solve(K[a, cam], [(x1 + x2) / 2, y2, 1])
                if ray[2] > -0.03:
                    continue
                depth = -cal_height[a, cam] / ray[2]
                if not 2 < depth < 55:
                    continue
                pos = P[a, cam, :3, 3] + ray * depth
                pos[2] += dimensions[cls][2] / 2
                if any(cls == v and np.linalg.norm(pos[:2] - q[:2]) < 2 for v, q in found):
                    continue
                found.append((cls, pos))
        active = [tr for tr in tracks if a - tr[-1][0] <= 3]
        used = set()
        if active and found:
            cost = np.array(
                [
                    [np.linalg.norm(tr[-1][2][:2] - p[:2]) if tr[-1][1] == c else 1e4 for c, p in found]
                    for tr in active
                ]
            )
            ii, jj = linear_sum_assignment(cost)
            for i, j in zip(ii, jj):
                if cost[i, j] < 4:
                    c, p = found[j]
                    active[i].append((a, c, p))
                    used.add(j)
        for j, (c, p) in enumerate(found):
            if j not in used:
                tracks.append([(a, c, p)])
    actors = []
    for tr in tracks:
        if len(tr) < 3:
            continue
        idx = [e[0] for e in tr]
        xyz = np.stack([e[2] for e in tr])
        # A robust linear motion seed over this short clip; SplatAD optimizes it.
        slopes = np.stack(
            [(xyz[j] - xyz[i]) / (times[idx[j]] - times[idx[i]]) for j in range(1, len(tr)) for i in range(j)]
        )
        vel = np.median(slopes, axis=0)
        vel[2] = 0
        if np.linalg.norm(vel) > 22:
            continue
        xyz0 = np.median(xyz - (times[idx] - times[idx[0]])[:, None] * vel, axis=0)
        mid = xyz0 + (times - times[idx[0]])[:, None] * vel
        actors.append(dict(centers=mid.tolist(), dims=dimensions[tr[0][1]], vel=vel.tolist()))
    return (
        np.concatenate(pts).astype("f"),
        np.concatenate(colors).astype("f"),
        np.concatenate(seed_times).astype("f"),
        actors,
    )
