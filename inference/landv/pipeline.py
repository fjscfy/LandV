"""Full9 model construction, conditional sampling, and conversion to native sensor outputs."""
import json
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load_file

from .joint import LandV
from .lidar import build_lidar, decode_depth_torch, pack_frame_cond, pack_x0_bfhw
from .video import WanT2VCond, make_sigmas, decode_to_numpy
from .wan.model import WanModel
from .wan.vae import WanVAE


def check_model_config(directory):
    config = json.loads((Path(directory) / "config.json").read_text())
    recipe = {"frames": 17, "patch": [2, 2, 8], "output_head": "local", "attn": "win3d",
              "attn_win": 32, "layers": 10, "rope_split": [16, 0, 48]}
    if (config.get("arm") != "A" or config.get("cross_modal") != "independent"
            or config.get("lidar_model_config") != recipe
            or config.get("lidar_known_frames") != 1 or config.get("lidar_patch") != [2, 2, 8]
            or config.get("lidar_output_head") != "local"
            or config.get("lidar_box_condition_convention") != "geometric_center_v2"):
        raise ValueError("Expected the published LandV 30-video/10-LiDAR checkpoint and config.")


def load_model(directory, intervals, device):
    check_model_config(directory)
    dit = WanModel(model_type="t2v", dim=1536, ffn_dim=8960, freq_dim=256, num_heads=12,
                   num_layers=30, in_dim=16, out_dim=16, text_len=512, eps=1e-6)
    video = WanT2VCond(dit, {"hdmap": 32, "plucker": 24, "cond_frame": 17, "box": 44},
                       box_tokens=True, cross_view=True, n_views=6)
    model = LandV(video, build_lidar("cpu"), intervals)
    weights = load_file(str(Path(directory) / "model.safetensors"), device="cpu")
    model.load_state_dict(weights, strict=True)
    return model.eval().to(device)


def load_text_encoder(wan_dir, device):
    from .wan.t5 import T5EncoderModel
    return T5EncoderModel(text_len=512, dtype=torch.bfloat16, device=device,
                             checkpoint_path=str(wan_dir / "models_t5_umt5-xxl-enc-bf16.pth"),
                             tokenizer_path=str(wan_dir / "google" / "umt5-xxl"))


def conditions(values, prefix, device):
    return {key.removeprefix(prefix): t.to(device) for key, t in values.items()
            if key.startswith(prefix)}


def load_vae(wan_dir, device):
    return WanVAE(z_dim=16, vae_pth=str(wan_dir / "Wan2.1_VAE.pth"), dtype=torch.float32,
                  device=device)


def first_latent(vae, values, device):
    if "first_latent" in values:
        return values["first_latent"].float().to(device)
    images = values["first_rgb"].to(device).permute(0, 3, 1, 2).unsqueeze(2).float()
    return torch.stack(vae.encode(list(images.div_(127.5).sub_(1))))


@torch.inference_mode()
def predict(model, vae, values, context, *, steps, shift, seed, device):
    first_video = first_latent(vae, values, device)
    context = context.to(device)
    video_cond = conditions(values, "video.", device)
    video_cond["box_tokens"] = conditions(values, "video_boxes.", device)
    frame = first_video.new_zeros(6, 17, 5, 60, 104)
    frame[:, :16, :1] = first_video
    frame[:, 16, :1] = 1
    video_cond["cond_frame"] = frame

    depth = torch.zeros(1, 17, 32, 1024, device=device)
    valid = torch.zeros_like(depth)
    depth[0, 0] = values["first_depth_m"]
    valid[0, 0] = values["first_valid"]
    known = depth.new_zeros(1, 17)
    known[:, 0] = 1
    first_lidar = pack_x0_bfhw(depth, valid)[:, :, :1]
    lidar_cond = conditions(values, "lidar.", device)
    lidar_cond["frame"] = pack_frame_cond(depth, valid, known)
    lidar_boxes = conditions(values, "lidar_boxes.", device)

    generator = torch.Generator(device=device).manual_seed(seed)
    video = torch.randn((6, 16, 5, 60, 104), generator=generator, device=device)
    lidar = torch.randn((1, 2, 17, 32, 1024), generator=generator, device=device)
    sigmas = make_sigmas(steps, shift, device)
    for i in range(steps):
        video[:, :, :1] = first_video
        lidar[:, :, :1] = first_lidar
        sigma = sigmas[i:i + 1]
        with torch.autocast("cuda", dtype=torch.bfloat16):
            velocity, range_prediction, validity_logits = model(
                list(video), sigma.repeat_interleave(6) * 1000, [context] * 6, video_cond,
                lidar, sigma, [context], lidar_boxes, lidar_cond)
        video += (sigmas[i + 1] - sigmas[i]) * velocity.float()
        probability = validity_logits.float().sigmoid()
        clean_lidar = torch.stack((probability * range_prediction.float(), 2 * probability - 1), 1)
        ratio = sigmas[i + 1] / sigmas[i]
        lidar = ratio * lidar + (1 - ratio) * clean_lidar
    if not all(torch.isfinite(t).all() for t in (video, range_prediction, validity_logits)):
        raise FloatingPointError("Nonfinite values during joint sampling")
    video[:, :, :1] = first_video
    rgb = np.stack(decode_to_numpy(vae, list(video)), axis=1).transpose(0, 1, 4, 2, 3)
    mask = probability[0] >= 0.5
    depth_m = decode_depth_torch(range_prediction[0].float().clamp(-1, 1)) * mask
    depth_m[0] = depth[0, 0]
    mask[0] = valid[0, 0].bool()
    probability[0, 0] = valid[0, 0]
    return {"video": rgb, "depth_m": depth_m.cpu().numpy(), "valid_prob": probability[0].cpu().numpy(),
            "valid_mask": mask.cpu().numpy()}
