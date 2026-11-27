"""Gated ring-adjacent cross-view attention. α=0 ⇒ residual is exactly zero."""
import torch
import torch.cuda.amp as amp
import torch.nn as nn
import torch.nn.functional as F
from .wan.model import rope_apply


def neighbor_frames(f, n_frames, dt):
    lo, hi = dt
    return [f + d for d in range(lo, hi + 1) if d != 0 and 0 <= f + d < n_frames]


class GatedCrossView(nn.Module):
    """Q from view v, K/V from v±1 (ring), latent-frame Δt window, skip Δt=0.

    QKV warm-started from this block's self-attn; output Linear and α are zero.
    """

    def __init__(self, self_attn, n_views=6, dt=(-1, 1)):
        super().__init__()
        self.n_views = n_views
        self.dt = dt
        self.heads = self_attn.num_heads
        self.head_dim = self_attn.head_dim
        self.q = nn.Linear(self_attn.dim, self_attn.dim)
        self.k = nn.Linear(self_attn.dim, self_attn.dim)
        self.v = nn.Linear(self_attn.dim, self_attn.dim)
        self.norm_q = nn.Identity() if isinstance(self_attn.norm_q, nn.Identity) else type(self_attn.norm_q)(self_attn.dim, eps=self_attn.eps)
        self.norm_k = nn.Identity() if isinstance(self_attn.norm_k, nn.Identity) else type(self_attn.norm_k)(self_attn.dim, eps=self_attn.eps)
        self.q.load_state_dict(self_attn.q.state_dict())
        self.k.load_state_dict(self_attn.k.state_dict())
        self.v.load_state_dict(self_attn.v.state_dict())
        if not isinstance(self.norm_q, nn.Identity):
            self.norm_q.load_state_dict(self_attn.norm_q.state_dict())
            self.norm_k.load_state_dict(self_attn.norm_k.state_dict())
        self.o = nn.Linear(self_attn.dim, self_attn.dim)
        self.o.load_state_dict(self_attn.o.state_dict())
        self.alpha = nn.Parameter(torch.zeros(1))

    def forward(self, x, grid_sizes, freqs):
        bv, seq, dim = x.shape
        views = self.n_views
        assert bv % views == 0, f"batch {bv} is not a multiple of n_views={views}"
        b = bv // views
        assert torch.equal(grid_sizes, grid_sizes[:1].expand_as(grid_sizes))
        n_frames, height, width = grid_sizes[0].tolist()
        spatial = height * width
        used = n_frames * spatial
        assert seq >= used

        q = self.norm_q(self.q(x)).view(bv, seq, self.heads, self.head_dim)
        k = self.norm_k(self.k(x)).view(bv, seq, self.heads, self.head_dim)
        v = self.v(x).view(bv, seq, self.heads, self.head_dim)
        q = rope_apply(q, grid_sizes, freqs)
        k = rope_apply(k, grid_sizes, freqs)

        q = q[:, :used].view(b, views, n_frames, spatial, self.heads, self.head_dim)
        k = k[:, :used].view(b, views, n_frames, spatial, self.heads, self.head_dim)
        v = v[:, :used].view(b, views, n_frames, spatial, self.heads, self.head_dim)
        k_left, k_right = torch.roll(k, 1, 1), torch.roll(k, -1, 1)
        v_left, v_right = torch.roll(v, 1, 1), torch.roll(v, -1, 1)

        chunks = []
        for frame in range(n_frames):
            ids = neighbor_frames(frame, n_frames, self.dt)
            query = q[:, :, frame].reshape(bv, spatial, self.heads, self.head_dim).transpose(1, 2)
            if not ids:
                chunks.append(query.new_zeros(bv, spatial, dim))
                continue
            key = torch.cat((k_left[:, :, ids], k_right[:, :, ids]), 2)
            value = torch.cat((v_left[:, :, ids], v_right[:, :, ids]), 2)
            key = key.reshape(bv, -1, self.heads, self.head_dim).transpose(1, 2)
            value = value.reshape(bv, -1, self.heads, self.head_dim).transpose(1, 2)
            out = F.scaled_dot_product_attention(query, key, value)
            chunks.append(out.transpose(1, 2).flatten(2))
        out = self.o(torch.cat(chunks, 1))
        if seq > used:
            out = F.pad(out, (0, 0, 0, seq - used))
        with amp.autocast(dtype=torch.float32):
            return out * torch.tanh(self.alpha)


class CrossViewBlock(nn.Module):
    """WanAttentionBlock with gated CV after self-attn."""

    def __init__(self, base, cv):
        super().__init__()
        self.base = base
        self.cv = cv

    def forward(self, x, e, seq_lens, grid_sizes, freqs, context, context_lens):
        base = self.base
        assert e.dtype == torch.float32
        with amp.autocast(dtype=torch.float32):
            mods = (base.modulation + e).chunk(6, dim=1)
        y = base.self_attn(base.norm1(x).float() * (1 + mods[1]) + mods[0],
                           seq_lens, grid_sizes, freqs)
        with amp.autocast(dtype=torch.float32):
            x = x + y * mods[2]
        x = x + self.cv(x, grid_sizes, freqs)
        x = x + base.cross_attn(base.norm3(x), context, context_lens)
        y = base.ffn(base.norm2(x).float() * (1 + mods[4]) + mods[3])
        with amp.autocast(dtype=torch.float32):
            x = x + y * mods[5]
        return x


def install_cross_view(dit, n_views=6, every=4, start=3, dt=(-1, 1)):
    device = dit.patch_embedding.weight.device
    for index in range(start, len(dit.blocks), every):
        block = dit.blocks[index]
        inner = block.base if hasattr(block, "box_attention") else block
        cv = GatedCrossView(inner.self_attn, n_views=n_views, dt=dt).to(device)
        if hasattr(block, "box_attention"):
            block.cv = cv
        else:
            dit.blocks[index] = CrossViewBlock(block, cv).to(device)
