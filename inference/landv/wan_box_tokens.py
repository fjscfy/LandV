"""Independent box cross-attention; no competition with the text softmax."""
import math

import torch
from torch import nn
from torch.nn import functional as F


class BoxTokenEncoder(nn.Module):
    # xyz(24), augmented uv(16), dimensions(3), heading sin/cos(2), frame(1).
    def __init__(self, dim, num_classes=10, max_instances=512, appearance_drop=0.5):
        super().__init__()
        self.register_buffer("frequencies", 2.0 ** torch.arange(6) * math.pi)
        self.classes = nn.Linear(num_classes, 32)
        self.instances = nn.Embedding(max_instances, 32)
        self.unknown_appearance = nn.Parameter(torch.randn(32) * 0.02)
        self.appearance_projection = nn.Linear(384, 32, bias=False)
        nn.init.zeros_(self.appearance_projection.weight)
        self.appearance_drop = appearance_drop
        self.mlp = nn.Sequential(nn.Linear(46 * 13 + 96, dim), nn.SiLU(), nn.Linear(dim, dim))

    def forward(self, data):
        geometry = data["geometry"]
        angles = geometry[..., None] * self.frequencies
        pos = torch.cat((geometry, angles.sin().flatten(-2), angles.cos().flatten(-2)), -1)
        cls = self.classes(F.one_hot(data["classes"], self.classes.in_features).to(geometry.dtype))
        inst = self.instances(data["instances"])
        app = self.unknown_appearance.expand(*geometry.shape[:-1], -1)
        if "appearance" in data:
            valid = data["appearance_valid"]
            if self.training and self.appearance_drop:
                keep = torch.rand(geometry.shape[0], self.instances.num_embeddings,
                                  device=geometry.device) >= self.appearance_drop
                valid = valid & keep.gather(1, data["instances"])
            delta = self.appearance_projection(data["appearance"].to(geometry.dtype))
            app = app + delta * valid[..., None]
        return self.mlp(torch.cat((pos, cls, inst, app), -1))


class BoxAttentionBlock(nn.Module):
    """Original Wan block, with a separate zero-output box branch before FFN.

    Attention is evaluated per latent frame to avoid a [video_tokens, boxes]
    full-clip mask. Empty/all-dropped rows return exactly zero, including after
    training; a real empty frame has its own learned empty token.
    """
    def __init__(self, base, window=4):
        super().__init__()
        self.base = base
        self.window = window
        dim = base.dim
        self.heads = base.num_heads
        self.q = nn.Linear(dim, dim)
        self.kv = nn.Linear(dim, 2 * dim)
        self.out = nn.Linear(dim, dim, bias=False)
        nn.init.zeros_(self.out.weight)
        self.empty = nn.Parameter(torch.randn(1, 1, dim) * 0.02)

    def box_attention(self, x, context, frames, valid, present, grid_sizes):
        b, seq, dim = x.shape
        assert torch.equal(grid_sizes, grid_sizes[:1].expand_as(grid_sizes))
        nf, nh, nw = grid_sizes[0].tolist()
        assert seq == nf * nh * nw, "Expected fixed, unpadded camera grids"
        context = torch.cat((context, self.empty.expand(b, -1, -1)), 1)
        kv = self.kv(context).reshape(b, -1, 2, self.heads, dim // self.heads)
        k, v = kv.unbind(2)
        k, v = k.transpose(1, 2), v.transpose(1, 2)
        chunks = []
        for g in range(nf):
            # Match causal supports [0], [1..4], [5..8], expanded by k pixels.
            lo, hi = (0, 0) if g == 0 else (4 * g - 3, 4 * g)
            mask = valid & (frames >= lo - self.window) & (frames <= hi + self.window)
            empty = ~mask.any(-1, keepdim=True)
            mask = torch.cat((mask, empty), -1) & present[:, None]
            query = x[:, g * nh * nw:(g + 1) * nh * nw]
            q = self.q(query).reshape(b, -1, self.heads, dim // self.heads).transpose(1, 2)
            # Give dropped rows a finite softmax then explicitly zero them.
            safe = mask.clone()
            safe[:, -1] |= ~present
            y = F.scaled_dot_product_attention(q, k, v, attn_mask=safe[:, None, None])
            y = y.transpose(1, 2).flatten(2)
            chunks.append(self.out(y) * present[:, None, None])
        return torch.cat(chunks, 1)

    def forward(self, x, e, seq_lens, grid_sizes, freqs, context, context_lens,
                box_context=None, box_frames=None, box_valid=None, box_present=None):
        base = self.base
        with torch.autocast("cuda", enabled=False):
            mods = (base.modulation + e).chunk(6, dim=1)
        y = base.self_attn(base.norm1(x).float() * (1 + mods[1]) + mods[0],
                           seq_lens, grid_sizes, freqs)
        with torch.autocast("cuda", enabled=False):
            x = x + y * mods[2]
        if getattr(self, "cv", None) is not None:
            x = x + self.cv(x, grid_sizes, freqs)
        x = x + base.cross_attn(base.norm3(x), context, context_lens)
        if box_context is not None:
            x = x + self.box_attention(base.norm3(x), box_context, box_frames,
                                       box_valid, box_present, grid_sizes)
        y = base.ffn(base.norm2(x).float() * (1 + mods[4]) + mods[3])
        with torch.autocast("cuda", enabled=False):
            x = x + y * mods[5]
        return x
