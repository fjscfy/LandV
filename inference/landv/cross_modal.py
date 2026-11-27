"""Cross-modal attention; independent legacy branches and shared/null pairs."""

import torch
import torch.nn as nn
import torch.nn.functional as F


class GatedCrossModal(nn.Module):
    """Q from one stream, K/V gathered from the other. No RoPE.

    q and o warm-start from the Q-side self-attn. k and v warm-start from the
    K/V-side self-attn. o is not zeroed: alpha already zeros the residual, and
    zeroing o would kill every gradient into this branch.
    """

    def __init__(self, q_attn, kv_attn):
        super().__init__()
        self.heads = q_attn.num_heads
        self.head_dim = q_attn.head_dim
        dim = q_attn.dim
        if kv_attn.dim != dim or kv_attn.num_heads != self.heads:
            raise ValueError("cross-modal streams must share dim and heads")
        self.q = nn.Linear(dim, dim)
        self.k = nn.Linear(dim, dim)
        self.v = nn.Linear(dim, dim)
        self.o = nn.Linear(dim, dim)
        self.norm_q = _copy_norm(q_attn, "norm_q")
        self.norm_k = _copy_norm(kv_attn, "norm_k")
        self.q.load_state_dict(q_attn.q.state_dict())
        self.o.load_state_dict(q_attn.o.state_dict())
        self.k.load_state_dict(kv_attn.k.state_dict())
        self.v.load_state_dict(kv_attn.v.state_dict())
        if not isinstance(self.norm_q, nn.Identity):
            self.norm_q.load_state_dict(q_attn.norm_q.state_dict())
        if not isinstance(self.norm_k, nn.Identity):
            self.norm_k.load_state_dict(kv_attn.norm_k.state_dict())
        self.alpha = nn.Parameter(torch.zeros(1))

    def forward(self, q, kv, buckets):
        """q, kv are [B, N, C]. buckets is (q_index, kv_index) LongTensors."""
        batch, n_q, dim = q.shape
        hq = self.norm_q(self.q(q)).view(batch, n_q, self.heads, self.head_dim)
        n_kv = kv.shape[1]
        hk = self.norm_k(self.k(kv)).view(batch, n_kv, self.heads, self.head_dim)
        hv = self.v(kv).view(batch, n_kv, self.heads, self.head_dim)
        parts = []
        slots = []
        for q_index, kv_index in buckets:
            q_index = q_index.to(q.device)
            kv_index = kv_index.to(q.device)
            query = hq.index_select(1, q_index).transpose(1, 2)
            key = hk.index_select(1, kv_index).transpose(1, 2)
            value = hv.index_select(1, kv_index).transpose(1, 2)
            attn = F.scaled_dot_product_attention(query, key, value)
            parts.append(self.o(attn.transpose(1, 2).reshape(batch, -1, dim)))
            slots.append(q_index)
        out = q.new_zeros(batch, n_q, dim)
        if parts:
            attended = torch.cat(parts, 1).to(out.dtype)
            index = torch.cat(slots, 0)
            slot = index.view(1, -1, 1).expand(batch, -1, dim)
            out = out.scatter(1, slot, attended)
        return out * torch.tanh(self.alpha).to(dtype=out.dtype)


def _copy_norm(attn, name):
    norm = getattr(attn, name)
    if isinstance(norm, nn.Identity):
        return nn.Identity()
    return type(norm)(attn.dim, eps=attn.eps)
