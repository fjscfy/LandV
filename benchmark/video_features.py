"""Feature extraction with the public pytorch-fid and W-CODA VideoGPT backends."""
import hashlib
import importlib.util
import os
from pathlib import Path
import tempfile
from urllib.request import urlopen
import shutil

import numpy as np
from PIL import Image

INCEPTION = "6726825d0af5f729cebd5821db510b11b1cfad8faad88a03f1befd49fb9129b2"
I3D = "55095f049e706479d48e221adcdb145b2b9dc930ba28b081ed72367ffaa32343"
WCODA = "e194e95253c34441fa6daa90e3f273d2e67cd6e1"
SOURCE = f"https://raw.githubusercontent.com/pixeli99/W-CODA2024-Track2/{WCODA}/fvd/videogpt"
I3D_URL = ("https://huggingface.co/spaces/LanguageBind/Open-Sora-Plan-v1.0.0/resolve/"
           "810fa8c4bdb3a4c8eec9bd57375c29bde6fb46de/opensora/eval/fvd/videogpt/i3d_pretrained_400.pt")
FID_URL = ("https://github.com/mseitzer/pytorch-fid/releases/download/fid_weights/"
           "pt_inception-2015-12-05-6726825d.pth")
FILES = {
    "torch/checkpoints/pt_inception-2015-12-05-6726825d.pth": (FID_URL, INCEPTION),
    "i3d_pretrained_400.pt": (I3D_URL, I3D),
    "wcoda/fvd.py": (SOURCE + "/fvd.py", "09f45f563e801f450e9991e50a046fcfb120b013b3254c87507d5e88e7b728ec"),
    "wcoda/pytorch_i3d.py": (SOURCE + "/pytorch_i3d.py", "e4b241d82ae0432cd19410ce4fb08ab1003c09721aca8b907cdb8a21e15086f8"),
}


def digest(path):
    result = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            result.update(block)
    return result.hexdigest()


def prepare_backends(cache):
    for name, (url, wanted) in FILES.items():
        path = cache / name
        if path.exists():
            if digest(path) != wanted:
                raise ValueError(f"SHA-256 mismatch for {path}. Remove or replace this file and retry.")
            continue
        path.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as stream:
            temporary = Path(stream.name)
        try:
            with urlopen(url, timeout=90) as source, temporary.open("wb") as target:
                shutil.copyfileobj(source, target)
            if digest(temporary) != wanted:
                raise ValueError(f"SHA-256 mismatch for {url}")
            os.replace(temporary, path)
        finally:
            temporary.unlink(missing_ok=True)


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class Extractor:
    def __init__(self, cache, device):
        import torch
        from pytorch_fid.inception import InceptionV3

        prepare_backends(cache)
        torch.hub.set_dir(str(cache / "torch"))
        self.device = torch.device(device)
        self.inception = InceptionV3([InceptionV3.BLOCK_INDEX_BY_DIM[2048]]).eval().to(device)
        model = load_module("wcoda_i3d", cache / "wcoda/pytorch_i3d.py").InceptionI3d
        self.i3d = model(400, in_channels=3).eval()
        weights = torch.load(cache / "i3d_pretrained_400.pt", map_location="cpu", weights_only=True)
        self.i3d.load_state_dict(weights)
        self.i3d.to(device)
        self.wcoda = load_module("wcoda_fvd", cache / "wcoda/fvd.py")

    def features(self, clip):
        import torch

        # clip is a single camera's 16 scored frames on the 224 x 400 common FoV.
        rgb = torch.from_numpy(np.ascontiguousarray(clip)).permute(0, 3, 1, 2).float().div_(255)
        with torch.inference_mode():
            fid = self.inception(rgb.to(self.device))[0].flatten(1).cpu().numpy()
            # W-CODA's top_center_crop removes the top row of its 225 x 400 image.
            frames = [np.asarray(Image.fromarray(f).resize((400, 225), Image.Resampling.BICUBIC)
                                 .crop((0, 1, 400, 225))) for f in clip]
            video = torch.from_numpy(np.stack(frames)).permute(3, 0, 1, 2).unsqueeze(0).float().div_(255)
            fvd = self.wcoda.get_fvd_logits(video, self.i3d, self.device).cpu().numpy()
        return fid, fvd[0]

    def distance(self, metric, pred, real):
        if metric == "fvd":
            import torch
            # Upstream covariance centers its input in place.
            return self.wcoda.frechet_distance(torch.from_numpy(pred.astype(np.float64)),
                                               torch.from_numpy(real.astype(np.float64)))
        mean_pred, mean_real = pred.mean(0), real.mean(0)
        if max(len(pred), len(real)) < pred.shape[1]:
            # For diagnostic subsets, the exact covariance square-root trace is the
            # sum of singular values of the centered feature cross-product.
            a, b = pred.astype(np.float64), real.astype(np.float64)
            a -= a.mean(0)
            b -= b.mean(0)
            a /= np.sqrt(len(a)-1)
            b /= np.sqrt(len(b)-1)
            trace = np.linalg.svd(a @ b.T, compute_uv=False).sum()
            return float(max(0, np.sum((mean_pred-mean_real)**2) + (a*a).sum() + (b*b).sum() - 2*trace))
        from pytorch_fid.fid_score import calculate_frechet_distance
        cov_pred, cov_real = np.cov(pred, rowvar=False), np.cov(real, rowvar=False)
        try:
            return float(calculate_frechet_distance(mean_pred, cov_pred, mean_real, cov_real))
        except ValueError as error:
            if "Imaginary component" not in str(error):
                raise
            eig, vec = np.linalg.eigh(cov_pred)
            root = (vec * np.sqrt(np.maximum(eig, 0))) @ vec.T
            middle = root @ cov_real @ root
            eig = np.linalg.eigvalsh((middle + middle.T) * 0.5)
            value = (np.sum((mean_pred - mean_real)**2) + np.trace(cov_pred) + np.trace(cov_real)
                     - 2 * np.sqrt(np.maximum(eig, 0)).sum())
            return float(max(0, value))
