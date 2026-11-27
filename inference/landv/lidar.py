"""Range-image branch of the published 30/10-block model."""
import math
import torch
from torch import nn
from torch.nn import functional as F

PATCH_FHW = (2, 2, 8)
TEXT_DIM, TEXT_LEN = 4096, 512
LIDAR_DIM, LIDAR_FFN, LIDAR_HEADS, LIDAR_LAYERS = 1536, 8960, 12, 10
LIDAR_ROPE_SPLIT = (16, 0, 48)
N_CLS, BOX_WINDOW_SECONDS = 10, 4 / 12
R_MIN, R_MAX = 0.5, 120.0


def _unpatchify_features(tokens, grid_sizes, patch_size, channels):
    """Wan head slot order with a selectable output channel count."""
    out = []
    for value, size in zip(tokens, grid_sizes.tolist()):
        value = value[:math.prod(size)].reshape(*size, *patch_size, channels)
        value = torch.einsum("fhwpqrc->cfphqwr", value)
        out.append(value.reshape(channels, *[a * b for a, b in zip(size, patch_size)]))
    return torch.stack(out)


class _SpatialConv(nn.Module):
    def __init__(self, channels_in, channels_out, groups=1):
        super().__init__()
        self.conv = nn.Conv3d(channels_in, channels_out, (1, 3, 3), groups=groups)

    def forward(self, value):
        value = F.pad(value, (1, 1, 0, 0, 0, 0), mode="circular")
        return self.conv(F.pad(value, (0, 0, 1, 1, 0, 0), mode="replicate"))


class LidarLocalHead(nn.Module):
    """G1: zero-initialized local spatial residual over the global DiT head."""
    def __init__(self, dim, patch_size):
        super().__init__()
        self.patch_size = patch_size
        self.global_proj = nn.Linear(dim, math.prod(patch_size) * 8)
        self.local = nn.Sequential(_SpatialConv(3, 16), nn.SiLU(),
                                   _SpatialConv(16, 16), nn.SiLU())
        self.mix = nn.Sequential(_SpatialConv(26, 26, groups=26), nn.SiLU(),
                                 nn.Conv3d(26, 16, 1), nn.SiLU())
        self.film = nn.Linear(dim, 32)
        self.out = nn.Conv3d(16, 2, 1)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def forward(self, noisy, tokens, embedding, dit, grid_sizes, global_out, known,
                noisy_zero=False):
        modulation = (dit.head.modulation + embedding.unsqueeze(1)).chunk(2, dim=1)
        conditioned = dit.head.norm(tokens) * (1 + modulation[1]) + modulation[0]
        features = self.global_proj(conditioned)
        features = _unpatchify_features(features, grid_sizes, self.patch_size, 8)
        features = unpack_temporal_first(features, noisy.size(2), self.patch_size[0])
        if noisy_zero:
            noisy = torch.zeros_like(noisy)
        local = self.local(torch.cat((noisy, known), dim=1))
        mixed = self.mix(torch.cat((local, features, global_out.to(local.dtype)), dim=1))
        scale, shift = self.film(embedding).reshape(
            embedding.size(0), 2, 16, 1, 1, 1).unbind(1)
        delta = self.out(F.silu(mixed * (1 + scale) + shift)).float()
        return global_out + delta


def encode_depth_torch(radius, r_min=R_MIN, r_max=R_MAX):
    import torch
    log_min = math.log(r_min)
    log_max = math.log(r_max)
    out = torch.zeros_like(radius)
    valid = radius >= r_min
    out = out.to(dtype=torch.float32)
    clamped = torch.clamp(radius, r_min, r_max)
    encoded = 2.0 * (torch.log(clamped) - log_min) / (log_max - log_min) - 1.0
    return torch.where(valid, encoded.to(dtype=radius.dtype), torch.zeros_like(radius))


def decode_depth_torch(encoded, r_min=R_MIN, r_max=R_MAX):
    import torch
    log_min = math.log(r_min)
    log_max = math.log(r_max)
    return torch.exp(log_min + (torch.clamp(encoded, -1.0, 1.0) + 1.0) / 2.0 * (log_max - log_min))


def pack_x0_bfhw(depth_m, valid):
    """depth_m, valid: [B,F,H,W] -> x0 [B,2,F,H,W]."""
    import torch
    d = encode_depth_torch(depth_m)
    v = valid.to(dtype=d.dtype)
    return torch.stack([v * d, 2.0 * v - 1.0], dim=1)


def temporal_patch_count(frames, patch_f):
    """Keep frame 0 alone, then group the remaining frames into temporal patches."""
    if patch_f == 1:
        return frames
    if (frames - 1) % patch_f:
        raise ValueError(
            f"frames={frames} needs 1 + k*patch_f for first-frame temporal packing; patch_f={patch_f}")
    return 1 + (frames - 1) // patch_f


def pack_temporal_first(x, patch_f):
    """[B,C,F,H,W] -> first-frame group plus uniform future groups."""
    import torch
    if patch_f == 1:
        return x
    temporal_patch_count(x.size(2), patch_f)
    first = x[:, :, :1].expand(-1, -1, patch_f, -1, -1)
    return torch.cat((first, x[:, :, 1:]), dim=2)


def unpack_temporal_first(x, frames, patch_f):
    """Inverse first-frame packing after the patch head; discard repeated frame-0 slots."""
    import torch
    if patch_f == 1:
        return x[:, :, :frames]
    expected = patch_f + frames - 1
    if x.size(2) != expected:
        raise ValueError(f"packed output has {x.size(2)} frames, expected {expected}")
    return torch.cat((x[:, :, :1], x[:, :, patch_f:]), dim=2)


def temporal_patch_times(times, patch_f):
    """[B,F] timestamps -> frame-0 time plus mean time of each future group."""
    import torch
    if patch_f == 1:
        return times
    temporal_patch_count(times.size(1), patch_f)
    future = times[:, 1:].reshape(times.size(0), -1, patch_f).mean(-1)
    return torch.cat((times[:, :1], future), dim=1)


def build_lidar_dit(device="cpu"):
    from .wan.model import WanModel
    model = WanModel(
        model_type="t2v",
        patch_size=PATCH_FHW,
        text_len=TEXT_LEN,
        in_dim=2,
        dim=LIDAR_DIM,
        ffn_dim=LIDAR_FFN,
        freq_dim=256,
        text_dim=TEXT_DIM,
        out_dim=2,
        num_heads=LIDAR_HEADS,
        num_layers=LIDAR_LAYERS,
    )
    return model.to(device)


def _time_rope(times, n_complex):
    """RoPE over time. Positions stay in seconds, divided by the group interval.

    Integer indices 0..8 span 8 rad on the fastest band. Raw seconds span ~1.29 rad,
    so most bands barely move. Dividing by patch_f/12 puts the clip back on that scale
    without dropping the irregular first gap.
    """
    import torch
    group_dt = PATCH_FHW[0] / 12.0
    pos = times.float() / group_dt
    omega = torch.pow(10000.0, -torch.arange(n_complex, device=times.device, dtype=torch.float32) / n_complex)
    phase = pos[..., None] * omega
    return torch.polar(torch.ones_like(phase), phase)


def _azimuth_rope(width, n_complex, device):
    import torch
    phi = -math.pi + (torch.arange(width, device=device) + 0.5) * (2.0 * math.pi / width)
    harmonics = torch.arange(1, n_complex + 1, device=device, dtype=torch.float32)
    phase = phi[:, None] * harmonics
    return torch.polar(torch.ones_like(phase), phase)


def _beam_rope(height, n_complex, device):
    import torch
    omega = torch.pow(10000.0, -torch.arange(n_complex, device=device, dtype=torch.float32) / n_complex)
    phase = torch.arange(height, device=device, dtype=torch.float32)[:, None] * omega
    return torch.polar(torch.ones_like(phase), phase)


def _rope_3d(times, h, w, n_complex, split):
    """[B, F*H*W, n_complex] complex RoPE over (time, beam, azimuth). n_beam=0 skips beam."""
    import torch
    b, f = times.shape
    n_t, n_b, n_a = split
    if n_t + n_b + n_a != n_complex:
        raise ValueError(f"rope split {split} != {n_complex} complex bands")
    dev = times.device
    parts = []
    if n_t:
        t = _time_rope(times, n_t)[:, :, None, None, :].expand(b, f, h, w, n_t)
        parts.append(t)
    if n_b:
        beam = _beam_rope(h, n_b, dev)[None, None, :, None, :].expand(b, f, h, w, n_b)
        parts.append(beam)
    if n_a:
        az = _azimuth_rope(w, n_a, dev)[None, None, None, :, :].expand(b, f, h, w, n_a)
        parts.append(az)
    return torch.cat(parts, -1).reshape(b, f * h * w, n_complex)


def _apply_rope(t, rope, n_heads, head_dim):
    import torch
    n_complex = head_dim // 2
    tc = torch.view_as_complex(t.float().reshape(*t.shape[:2], n_heads, n_complex, 2))
    out = tc * rope[:, :, None, :]
    return torch.view_as_real(out).flatten(3).to(t.dtype)


def _sdpa(q, k, v):
    import torch.nn.functional as F
    return F.scaled_dot_product_attention(
        q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)).transpose(1, 2).flatten(2)


def make_win3d(attn, win_w, shift, rope_split=None):
    """3D attention over (F, H, win_w). Azimuth is circular, so shift is a roll."""
    import torch
    split = LIDAR_ROPE_SPLIT if rope_split is None else tuple(rope_split)
    n_heads, head_dim = attn.num_heads, attn.head_dim

    def forward(x, seq_lens, grid_sizes, freqs):
        b = x.size(0)
        f, h, w = [int(v) for v in grid_sizes[0].tolist()]
        if w % win_w:
            raise ValueError(f"azimuth {w} is not divisible by window {win_w}")
        useful = f * h * w
        tok, pad = x[:, :useful], x[:, useful:]
        times = attn._lidar_query_times
        if times.size(1) != f:
            times = times.view(b, f, -1).mean(-1)
        rope = _rope_3d(times, h, w, head_dim // 2, split)
        q = _apply_rope(attn.norm_q(attn.q(tok)).view(b, useful, n_heads, head_dim), rope, n_heads, head_dim)
        k = _apply_rope(attn.norm_k(attn.k(tok)).view(b, useful, n_heads, head_dim), rope, n_heads, head_dim)
        v = attn.v(tok).view(b, useful, n_heads, head_dim)
        nwin = w // win_w

        def to_win(t):
            t = t.view(b, f, h, w, n_heads, head_dim)
            if shift:
                t = torch.roll(t, shifts=win_w // 2, dims=3)
            t = t.view(b, f, h, nwin, win_w, n_heads, head_dim)
            return t.permute(0, 3, 1, 2, 4, 5, 6).reshape(b * nwin, f * h * win_w, n_heads, head_dim)

        y = _sdpa(to_win(q), to_win(k), to_win(v))
        y = y.view(b, nwin, f, h, win_w, -1).permute(0, 2, 3, 1, 4, 5).reshape(b, f, h, w, -1)
        if shift:
            y = torch.roll(y, shifts=-(win_w // 2), dims=3)
        out = attn.o(y.reshape(b, useful, -1))
        return torch.cat([out, pad], 1) if pad.numel() else out

    attn.forward = forward


class LidarCondDiT:
    """Dense condition branches matching DiT patch.

    The published state dictionary supplies the trained dense condition projections.
    """

    def __init__(self, dit, cond_channels: dict, null_std: float = 0.02, zero_init: bool = True):
        import torch
        import torch.nn as nn
        self.dit = dit
        device = dit.patch_embedding.weight.device
        pf, ph, pw = dit.patch_size
        self.cond_branches = nn.ModuleDict({
            name: nn.Conv3d(c_in, dit.dim, kernel_size=(pf, ph, pw), stride=(pf, ph, pw), device=device)
            for name, c_in in cond_channels.items()
        }).to(device)
        self.cond_nulls = nn.ParameterDict({
            name: nn.Parameter(torch.randn(c, device=device) * null_std)
            for name, c in cond_channels.items()
        })
        for conv in self.cond_branches.values():
            if zero_init:
                nn.init.zeros_(conv.weight)
                nn.init.zeros_(conv.bias)
            else:
                nn.init.normal_(conv.weight, std=0.02)
                nn.init.zeros_(conv.bias)
        dit.lidar_cond_branches = self.cond_branches
        dit.lidar_cond_nulls = self.cond_nulls

    def parameters(self):
        # branches/nulls are registered on dit; do not double-yield
        yield from self.dit.parameters()


def install_lidar_box_tokens(model, device, window_seconds=BOX_WINDOW_SECONDS):
    """30-dim LiDAR box encoder + latter-half independent box cross-attn (zero-out)."""
    import torch
    from torch import nn
    import torch.nn.functional as F

    class LidarBoxTokenEncoder(nn.Module):
        def __init__(self, dim, num_classes=N_CLS, max_instances=512, appearance_drop=0.5):
            super().__init__()
            self.register_buffer("frequencies", 2.0 ** torch.arange(6) * math.pi)
            self.classes = nn.Linear(num_classes, 32)
            self.instances = nn.Embedding(max_instances, 32)
            self.unknown_appearance = nn.Parameter(torch.randn(32) * 0.02)
            self.appearance_projection = nn.Linear(384, 32, bias=False)
            nn.init.zeros_(self.appearance_projection.weight)
            self.appearance_drop = appearance_drop
            self.mlp = nn.Sequential(nn.Linear(30 * 13 + 96, dim), nn.SiLU(), nn.Linear(dim, dim))

        def forward(self, geometry, classes, instances, appearance=None, appearance_valid=None):
            angles = geometry[..., None] * self.frequencies
            pos = torch.cat((geometry, angles.sin().flatten(-2), angles.cos().flatten(-2)), -1)
            cls = self.classes(F.one_hot(classes, self.classes.in_features).to(geometry.dtype))
            inst = self.instances(instances.clamp(max=self.instances.num_embeddings - 1))
            app = self.unknown_appearance.expand(*geometry.shape[:-1], -1)
            if appearance is not None:
                valid = appearance_valid
                if self.training and self.appearance_drop:
                    keep = torch.rand(geometry.shape[0], self.instances.num_embeddings,
                                      device=geometry.device) >= self.appearance_drop
                    valid = valid & keep.gather(1, instances)
                app = app + self.appearance_projection(appearance.to(geometry.dtype)) * valid[..., None]
            return self.mlp(torch.cat((pos, cls, inst, app), -1))

    class LidarBoxAttentionBlock(nn.Module):
        def __init__(self, base, window_seconds=window_seconds):
            super().__init__()
            self.base = base
            self.window_seconds = float(window_seconds)
            self.heads = base.num_heads
            dim = base.dim
            self.q = nn.Linear(dim, dim)
            self.kv = nn.Linear(dim, 2 * dim)
            self.out = nn.Linear(dim, dim, bias=False)
            nn.init.zeros_(self.out.weight)
            self.empty = nn.Parameter(torch.randn(1, 1, dim) * 0.02)

        def box_attention(self, x, context, box_times, valid, present, query_times, grid_sizes):
            b, seq, dim = x.shape
            nf, nh, nw = [int(v) for v in grid_sizes[0].tolist()]
            useful = nf * nh * nw
            context = torch.cat((context, self.empty.expand(b, -1, -1)), 1)
            kv = self.kv(context).reshape(b, -1, 2, self.heads, dim // self.heads)
            k, v = kv.unbind(2)
            k, v = k.transpose(1, 2), v.transpose(1, 2)
            chunks = []
            for g in range(nf):
                q_t = query_times[:, g:g + 1]
                mask = valid & ((box_times - q_t).abs() <= self.window_seconds)
                empty = ~mask.any(-1, keepdim=True)
                mask = torch.cat((mask, empty), -1) & present[:, None]
                query = x[:, g * nh * nw:(g + 1) * nh * nw]
                q = self.q(query).reshape(b, -1, self.heads, dim // self.heads).transpose(1, 2)
                safe = mask.clone()
                safe[:, -1] = safe[:, -1] | (~present)
                y = F.scaled_dot_product_attention(q, k, v, attn_mask=safe[:, None, None])
                y = y.transpose(1, 2).flatten(2)
                chunks.append(self.out(y) * present[:, None, None])
            out = torch.cat(chunks, 1)
            if seq > useful:
                out = torch.cat([out, x.new_zeros(b, seq - useful, dim)], 1)
            return out

        def forward(self, x, e, seq_lens, grid_sizes, freqs, context, context_lens,
                    box_context=None, box_times=None, box_valid=None, box_present=None,
                    query_times=None, **_extra):
            base = self.base
            with torch.autocast("cuda", enabled=False):
                mods = (base.modulation.to(e.dtype) + e).chunk(6, dim=1)
            y = base.self_attn(
                base.norm1(x).float() * (1 + mods[1]) + mods[0],
                seq_lens, grid_sizes, freqs)
            with torch.autocast("cuda", enabled=False):
                x = x + y * mods[2]
            if hasattr(self, "cv"):
                x = x + self.cv(x, grid_sizes, freqs, query_times)
            x = x + base.cross_attn(base.norm3(x), context, context_lens)
            if box_context is not None:
                x = x + self.box_attention(
                    base.norm3(x), box_context, box_times, box_valid, box_present,
                    query_times, grid_sizes)
            y = base.ffn(base.norm2(x).float() * (1 + mods[4]) + mods[3])
            with torch.autocast("cuda", enabled=False):
                x = x + y * mods[5]
            return x

    enc = LidarBoxTokenEncoder(model.dim).to(device)
    model.lidar_box_encoder = enc
    n = len(model.blocks)
    for i in range(n // 2, n):
        model.blocks[i] = LidarBoxAttentionBlock(model.blocks[i]).to(device)
    model._lidar_box_tokens = True
    return model


def pack_frame_cond(depth_m, valid, known_frames):
    """Build dense [B,3,F,H,W] from clean GT; known_frames: [B,F] float 0/1.

    Channels: encoded depth (clean), signed valid (2v-1), broadcast frame mask.
    Unknown frames still carry zeros in data channels; mask channel encodes knownness.
    Drop = known_frames all 0 → caller should replace data with null via LidarCondDiT nulls.
    """
    import torch
    d = encode_depth_torch(depth_m)
    v = valid.to(dtype=d.dtype)
    # zero out data on unknown frames so model cannot peek future GT via this branch
    kf = known_frames.to(dtype=d.dtype)[:, :, None, None]
    d = d * kf
    v_signed = (2.0 * v - 1.0) * kf
    mask_ch = known_frames.to(dtype=d.dtype)[:, :, None, None].expand_as(d)
    return torch.stack([d, v_signed, mask_ch], dim=1)  # B,3,F,H,W


def build_lidar(device):
    model = build_lidar_dit(device)
    model.lidar_beam_embedding = nn.Parameter(torch.zeros(16, model.dim, device=device))
    for index, block in enumerate(model.blocks):
        make_win3d(block.self_attn, 32, shift=bool(index % 2))
    install_lidar_box_tokens(model, device)
    LidarCondDiT(model, {"box_raster": 12, "hdmap": 4, "plucker": 7, "frame": 3}, zero_init=True)
    model.lidar_local_head = LidarLocalHead(model.dim, model.patch_size).to(device)
    model._lidar_output_head = "local"
    return model
