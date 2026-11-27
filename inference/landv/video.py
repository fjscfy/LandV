"""Video conditioning and decoding."""
import torch
import torch.nn as nn
from .wan.model import WanModel


class WanT2VCond(nn.Module):
    """Wan video stream with spatial conditions, object tokens, and cross-view blocks."""

    def __init__(self, dit: WanModel, cond_channels: dict, null_std: float = 0.02,
                 box_tokens=False, box_window=4, cross_view=False, n_views=6,
                 appearance_drop=0.5):
        super().__init__()
        self.dit = dit
        self.box_encoder = None
        if box_tokens:
            from .wan_box_tokens import BoxTokenEncoder, BoxAttentionBlock
            self.box_encoder = BoxTokenEncoder(
                dit.dim, appearance_drop=appearance_drop).to(dit.patch_embedding.weight.device)
            for index in range(len(dit.blocks) // 2, len(dit.blocks)):
                dit.blocks[index] = BoxAttentionBlock(dit.blocks[index], window=box_window).to(
                    dit.patch_embedding.weight.device)
        if cross_view:
            from .wan_cross_view import install_cross_view
            install_cross_view(dit, n_views=n_views)
        device = dit.patch_embedding.weight.device
        self.cond_branches = nn.ModuleDict({
            name: nn.Conv3d(c_in, dit.dim, kernel_size=(1, 4, 4), stride=(1, 2, 2),
                            padding=(0, 1, 1), device=device)  # time folded into channels
            for name, c_in in cond_channels.items()})
        self.cond_nulls = nn.ParameterDict({
            name: nn.Parameter(torch.randn(c, device=device) * null_std)
            for name, c in cond_channels.items()})
        for conv in self.cond_branches.values():
            nn.init.zeros_(conv.weight)
            nn.init.zeros_(conv.bias)

    def __getattr__(self, name):
        try:
            return super().__getattr__(name)
        except AttributeError:
            dit = self.__dict__.get("_modules", {}).get("dit")
            if dit is None:
                raise
            return getattr(dit, name)


def shift_sigma(u, shift):
    """Wan timestep shift: sigma = s*u / (1 + (s-1)*u). shift=1 -> identity."""
    if shift == 1.0:
        return u
    return shift * u / (1.0 + (shift - 1.0) * u)


def make_sigmas(num_steps, shift, device):
    """(num_steps+1,) from 1 -> 0, shift-warped like Wan's inference."""
    sigmas = torch.linspace(1.0, 0.0, num_steps + 1, device=device, dtype=torch.float32)
    return shift_sigma(sigmas, shift)


@torch.no_grad()
def decode_to_numpy(vae, latents):
    """latents: list of [16, F', h, w] -> list of uint8 [T, H, W, 3]."""
    videos = vae.decode(latents)
    return [((v.permute(1, 2, 3, 0) + 1) * 127.5).clamp(0, 255).to(torch.uint8).cpu().numpy()
            for v in videos]
