"""LandV-Bench video cohort, prediction identity and common-FoV transform."""
import hashlib
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from PIL import Image

DATA = Path(__file__).resolve().parent / "data"
FILES = {
    "windows.json": "8972fbac4d473772fe2d54e48d80fecf28fa60bd59f02efa93ebe6c7bf8e49f7",
    "seed_table.json": "4e672102108b823c7fb1b7a33a6d742fde9e7dbd1d25a204b97beeb47257a8dd",
    "camera_files.json": "ea6072d1c962f61698f681e208b24807a94c16e50b548be7fcd4720e0eed94b4",
}
ALIGNMENT = "common_fov_clip_round_v2"
# x0, y0, x1, y1 in native pixel coordinates.
RAW_BOX = (87.5, 52.0, 1512.5, 850.0)
LANDV_BOX = tuple(x * scale + offset for x, scale, offset in
                  zip(RAW_BOX, (853/1600, 479/900)*2, (-10, 1)*2))
CAMERAS = ("CAM_FRONT_LEFT", "CAM_FRONT", "CAM_FRONT_RIGHT",
           "CAM_BACK_RIGHT", "CAM_BACK", "CAM_BACK_LEFT")


def protocol_file(name):
    content = (DATA / name).read_bytes()
    if hashlib.sha256(content).hexdigest() != FILES[name]:
        raise ValueError(f"{name} differs from the published video evaluation cohort")
    return json.loads(content)


def align_rgb(rgb, box):
    """Resize each float plane, clip and round exactly once, as in the paper."""
    out = []
    for plane in rgb.transpose(2, 0, 1):
        resized = Image.fromarray(plane.astype(np.float32)).resize(
            (400, 224), Image.Resampling.BICUBIC, box=box)
        out.append(np.rint(np.clip(np.asarray(resized), 0, 255)).astype(np.uint8))
    return np.stack(out, axis=-1)


def real_clip(root, filenames, view):
    frames = []
    for row in filenames[1:17]:
        path = root / row[view]
        with Image.open(path) as image:
            if image.size != (1600, 900):
                raise ValueError(f"{path}: expected an original 1600 x 900 nuScenes image")
            frames.append(align_rgb(np.asarray(image.convert("RGB")), RAW_BOX))
    return np.stack(frames)


def prediction(path, case, repeat, seed, geometry, *, check_only=False):
    sizes = {"landv": (480, 832), "raw": (900, 1600), "aligned": (224, 400)}
    with np.load(path, allow_pickle=False) as contents:
        expected = {"scene": case["scene"], "repeat": repeat, "seed": seed,
                    "camera_names": CAMERAS, "tokens": case["tokens"]}
        if "token_indices" in contents:
            expected["token_indices"] = list(range(17))
        if "alignment_version" in contents and geometry == "aligned":
            expected["alignment_version"] = ALIGNMENT
        for key in ("seed", "repeat"):
            if key not in contents or contents[key].shape != () or contents[key].dtype.kind not in "iu":
                raise ValueError(f"{path}: {key} must be an integer scalar")
        for name, value in expected.items():
            if name not in contents or not np.array_equal(contents[name], value):
                raise ValueError(f"{path}: {name} does not match the frozen window/repeat")
        # Read the NPY header without inflating an entire clip during preflight.
        with ZipFile(path) as archive, archive.open("video.npy") as stream:
            version = np.lib.format.read_magic(stream)
            reader = {(1, 0): np.lib.format.read_array_header_1_0,
                      (2, 0): np.lib.format.read_array_header_2_0}.get(version)
            if reader is None:
                raise ValueError(f"{path}: unsupported video.npy header {version}")
            shape, _, dtype = reader(stream)
            payload_size = archive.getinfo("video.npy").file_size - stream.tell()
        if shape != (17, 6, 3, *sizes[geometry]) or dtype != np.uint8:
            raise ValueError(f"{path}: expected uint8 (17,6,3,{sizes[geometry]}), got {shape} {dtype}")
        if payload_size != int(np.prod(shape)) * dtype.itemsize:
            raise ValueError(f"{path}: truncated or oversized video array")
        if not check_only:
            return contents["video"]


def generated_clip(video, view, geometry):
    frames = video[1:17, view].transpose(0, 2, 3, 1)
    if geometry == "aligned":
        return np.ascontiguousarray(frames)
    box = LANDV_BOX if geometry == "landv" else RAW_BOX
    return np.stack([align_rgb(frame, box) for frame in frames])
