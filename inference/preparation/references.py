"""Read per-window nuScenes references or explicitly supplied object images."""

import hashlib
import json

import numpy as np
from safetensors import safe_open


WINDOW_POLICY = "random-outside-window-v1"
USER_IMAGES = "user-images"


def window_id(tokens):
    return hashlib.sha256("\n".join(tokens).encode("utf-8")).hexdigest()


def load_references(path, tokens, tracks):
    if path is None:
        return {}, "none"

    with safe_open(path, framework="np") as features:
        metadata = features.metadata() or {}
        policy = metadata.get("reference_policy")
        if policy == WINDOW_POLICY:
            window = window_id(tokens)
            covered = json.loads(metadata.get("windows", "[]"))
            if not isinstance(covered, list) or window not in covered:
                raise ValueError(
                    f"{path} has no references prepared for the window starting at {tokens[0]}. "
                    "Run prepare_references.py with the matching --cases or --scene/--start-frame."
                )
            prefix = window + ":"
        elif policy == USER_IMAGES:
            prefix = ""
        else:
            raise ValueError(
                f"{path} has an unknown or missing reference_policy ({policy!r}). "
                "Rebuild it with prepare_references.py --nuscenes, or use --images for your own crops."
            )

        keys = set(features.keys())
        references = {}
        for token, track in tracks.items():
            key = prefix + token
            if key in keys:
                vector = features.get_tensor(key)
                if (
                    vector.shape != (384,)
                    or vector.dtype not in (np.float16, np.float32)
                    or not np.isfinite(vector).all()
                ):
                    raise ValueError(
                        f"{key} must contain a finite 384-element float16 or float32 vector"
                    )
                references[track] = vector
    return references, policy
