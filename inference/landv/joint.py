"""Full9 independent bidirectional cross-attention model."""
import torch
from torch import nn
from .cross_modal import GatedCrossModal
from .routing import ENABLED, enabled_pairs, run_joint, assign_views, build_buckets

N_VIEWS = 6


def _attn(block):
    base = block.base if hasattr(block, "base") else block
    return base.self_attn


def build_cross_modules(video, lidar, enabled=ENABLED, layer_pairs=None):
    to_video, to_lidar = [], []
    for video_i, lidar_i in (enabled_pairs(enabled) if layer_pairs is None else layer_pairs):
        video_attn = _attn(video.blocks[video_i])
        lidar_attn = _attn(lidar.blocks[lidar_i])
        to_video.append(GatedCrossModal(video_attn, lidar_attn))
        to_lidar.append(GatedCrossModal(lidar_attn, video_attn))
    return to_video, to_lidar


class _ReshapeCross(nn.Module):
    """Video blocks keep views in the batch. Gather indices use view as a token axis."""

    def __init__(self, inner, n_views, to_video):
        super().__init__()
        self.inner = inner
        self.n_views = n_views
        self.to_video = to_video

    def forward(self, query, key, buckets):
        if self.to_video:
            batch = key.shape[0]
            seq, dim = query.shape[1], query.shape[2]
            flat = query.reshape(batch, self.n_views * seq, dim)
            out = self.inner(flat, key, buckets)
            return out.reshape(batch * self.n_views, seq, dim)
        batch = query.shape[0]
        seq, dim = key.shape[1], key.shape[2]
        flat = key.reshape(batch, self.n_views * seq, dim)
        return self.inner(query, flat, buckets)


def _video_stem(model, latents, timesteps, context, conditions):
    from .wan.model import sinusoidal_embedding_1d
    dit = model.dit
    device = dit.patch_embedding.weight.device
    if dit.freqs.device != device:
        dit.freqs = dit.freqs.to(device)
    hidden = [dit.patch_embedding(sample.unsqueeze(0)) for sample in latents]
    if conditions is not None and model.cond_branches:
        deltas = [sum(branch(conditions[name][i:i + 1])
                      for name, branch in model.cond_branches.items())
                  for i in range(len(hidden))]
        hidden = [sample + delta for sample, delta in zip(hidden, deltas)]
    grid_sizes = torch.stack([torch.tensor(sample.shape[2:], dtype=torch.long) for sample in hidden])
    frames, height, width = [int(v) for v in grid_sizes[0].tolist()]
    if (frames, height, width) != (5, 30, 52):
        raise RuntimeError(f"video tokens are {(frames, height, width)}, expected (5, 30, 52)")
    seq_len = frames * height * width
    hidden = [sample.flatten(2).transpose(1, 2) for sample in hidden]
    hidden = torch.cat(hidden, 0)
    seq_lens = torch.full((hidden.shape[0],), seq_len, dtype=torch.long, device=device)
    with torch.autocast("cuda", enabled=False):
        time_embed = dit.time_embedding(sinusoidal_embedding_1d(dit.freq_dim, timesteps).float())
        e0 = dit.time_projection(time_embed).unflatten(1, (6, dit.dim))
    weight = dit.text_embedding[0].weight
    text = dit.text_embedding(torch.stack([
        torch.cat([row.to(weight.dtype), row.new_zeros(dit.text_len - row.size(0), row.size(1)).to(weight.dtype)])
        for row in context]))
    box_kwargs = {}
    if model.box_encoder is not None and conditions is not None and "box_tokens" in conditions:
        data = conditions["box_tokens"]
        box_kwargs = dict(box_context=model.box_encoder(data), box_frames=data["frames"],
                          box_valid=data["valid"], box_present=data["present"])
    return hidden, {
        "kwargs": dict(e=e0, seq_lens=seq_lens, grid_sizes=grid_sizes, freqs=dit.freqs,
                       context=text, context_lens=None),
        "box_kwargs": box_kwargs, "e": time_embed, "grid_sizes": grid_sizes,
    }


def _video_head(model, hidden, state):
    dit = model.dit
    hidden = dit.head(hidden, state["e"])
    return torch.stack(dit.unpatchify(hidden, state["grid_sizes"])).float()


def _lidar_stem(model, x_sigma, sigma, context_list, box_batch, conditions):
    from .wan.model import sinusoidal_embedding_1d
    device = model.patch_embedding.weight.device
    if model.freqs.device != device:
        model.freqs = model.freqs.to(device)
    from .lidar import pack_temporal_first, temporal_patch_times
    pf = model.patch_size[0]
    hidden = model.patch_embedding(pack_temporal_first(x_sigma, pf))
    hidden = hidden + model.lidar_beam_embedding[:hidden.size(3)].T[None, :, None, :, None]
    if conditions and hasattr(model, "lidar_cond_branches"):
        delta = 0
        for name, branch in model.lidar_cond_branches.items():
            delta = delta + branch(pack_temporal_first(conditions[name], pf))
        hidden = hidden + delta
    grid_sizes = torch.tensor(hidden.shape[2:], dtype=torch.long, device=device)[None].expand(x_sigma.shape[0], -1)
    frames, height, width = [int(v) for v in grid_sizes[0].tolist()]
    if (frames, height, width) != (9, 16, 128):
        raise RuntimeError(f"lidar tokens are {(frames, height, width)}, expected (9, 16, 128)")
    hidden = hidden.flatten(2).transpose(1, 2)
    seq_lens = torch.full((hidden.shape[0],), hidden.shape[1], dtype=torch.long, device=device)
    timesteps = (sigma * 1000.0).to(dtype=torch.float32)
    with torch.autocast("cuda", enabled=False):
        time_embed = model.time_embedding(sinusoidal_embedding_1d(model.freq_dim, timesteps).float())
        e0 = model.time_projection(time_embed).unflatten(1, (6, model.dim))
    weight = model.text_embedding[0].weight
    text = model.text_embedding(torch.stack([
        torch.cat([row.to(weight.dtype), row.new_zeros(model.text_len - row.size(0), row.size(1)).to(weight.dtype)])
        for row in context_list]))
    box_ctx = model.lidar_box_encoder(
        box_batch["geometry"], box_batch["classes"], box_batch["instances"],
        box_batch.get("appearance"), box_batch.get("appearance_valid"))
    kwargs = dict(
        e=e0, seq_lens=seq_lens, grid_sizes=grid_sizes, freqs=model.freqs,
        context=text, context_lens=None,
        box_context=box_ctx, box_times=box_batch["times"], box_valid=box_batch["valid"],
        box_present=box_batch["valid"].any(dim=-1), query_times=temporal_patch_times(box_batch["query_times"], pf))
    query_times = temporal_patch_times(box_batch["query_times"], pf)
    return hidden, {"kwargs": kwargs, "e0": e0, "e": time_embed, "seq_lens": seq_lens,
                    "grid_sizes": grid_sizes, "context": text, "query_times": query_times,
                    "x_sigma": x_sigma, "conditions": conditions}


def _lidar_head(model, hidden, state):
    from .lidar import unpack_temporal_first
    tokens = hidden
    projected = model.head(tokens, state["e"])
    out = torch.stack([
        sample.float() for sample in model.unpatchify(projected, state["grid_sizes"])
    ], 0)
    out = unpack_temporal_first(out, 17, model.patch_size[0])
    if hasattr(model, "lidar_local_head"):
        conditions = state.get("conditions")
        if conditions is None or "frame" not in conditions:
            raise ValueError("local LiDAR output head requires the frame condition")
        output_head = getattr(model, "_lidar_output_head", "plain")
        out = model.lidar_local_head(
            state["x_sigma"], tokens, state["e"], model, state["grid_sizes"], out,
            conditions["frame"][:, 2:3], output_head == "local_noisy_zero")
    return out[:, 0], out[:, 1]

class LandV(nn.Module):
    def __init__(self, video, lidar, intervals):
        super().__init__()
        self.video = video
        self.lidar = lidar
        to_video, to_lidar = build_cross_modules(video, lidar)
        self.to_video = nn.ModuleList(_ReshapeCross(m, 6, True) for m in to_video)
        self.to_lidar = nn.ModuleList(_ReshapeCross(m, 6, False) for m in to_lidar)
        self.video_buckets, self.lidar_buckets = build_buckets(assign_views(intervals))

    def forward(self, video_latents, video_t, video_context, video_conditions,
                lidar_x, lidar_sigma, lidar_context, lidar_box, lidar_conditions):
        video, vs = _video_stem(self.video, video_latents, video_t, video_context, video_conditions)
        lidar, ls = _lidar_stem(self.lidar, lidar_x, lidar_sigma, lidar_context, lidar_box, lidar_conditions)

        def video_block(index, hidden):
            block = self.video.blocks[index]
            extra = vs["box_kwargs"] if hasattr(block, "box_attention") else {}
            return block(hidden, **vs["kwargs"], **extra)

        def lidar_block(index, hidden):
            block = self.lidar.blocks[index]
            _attn(block)._lidar_query_times = ls["query_times"]
            if hasattr(block, "base"):
                return block(hidden, **ls["kwargs"])
            return block(hidden, e=ls["e0"], seq_lens=ls["seq_lens"], grid_sizes=ls["grid_sizes"],
                         freqs=self.lidar.freqs, context=ls["context"], context_lens=None)

        video, lidar = run_joint(video, lidar, video_block, lidar_block, self.to_video,
                                 self.to_lidar, self.video_buckets, self.lidar_buckets,
                                 n_video=len(self.video.blocks), n_lidar=len(self.lidar.blocks))
        depth, validity = _lidar_head(self.lidar, lidar, ls)
        return _video_head(self.video, video, vs), depth, validity
