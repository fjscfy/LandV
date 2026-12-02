# Copyright 2025 the authors of NeuRAD and contributors.
# Copyright 2022 the Regents of the University of California, Nerfstudio Team and contributors. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# LandV modification: handle fully static scenes and preserve single-actor poses.
"""Retain the actor dimension for a single track and support fully static scenes."""

import torch
from nerfstudio.cameras.lidars import transform_points_pairwise
from nerfstudio.models.splatad import SplatADModel
from nerfstudio.model_components.dynamic_actors import DynamicActors


class SingleActorTracks(DynamicActors):
    def get_boxes2world(self, query_times, flatten=True):
        # Stock interpolation squeezes the final time dimension. A one-element
        # vector would discard the query axis and then also squeeze the actor axis.
        return super().get_boxes2world(query_times.reshape(-1, 1), flatten)


class SmallActorSplatAD(SplatADModel):
    @torch.no_grad()
    def split_seed_points(self, seed_points):
        if self.dynamic_actors.n_actors:
            return super().split_seed_points(seed_points)
        points, colors, times = seed_points
        # Stock SplatAD groups by time before pruning its static seed set.
        ordered = torch.cat(
            [torch.cat((points[times == t], colors[times == t]), dim=1) for t in times.unique()]
        )
        return self.prune_seed_points(ordered), []

    def _get_actor_adjusted_means(self, means, times, ids, calc_vels=True):
        if not self.dynamic_actors.n_actors:
            return means, torch.zeros_like(means) if calc_vels else None
        assert self.dynamic_actors.n_actors == 1
        poses, _ = self.dynamic_actors.get_boxes2world(times, flatten=False)
        transform = poses.reshape(1, 4, 4)
        if self.training:
            flip = torch.eye(4, device=means.device).unsqueeze(0)
            flip[:, 0, 0] -= (
                2 * (torch.rand(1, device=means.device) < self.config.actor_flip_probability).float()
            )
            transform = transform @ flip
        inds = (ids.reshape(-1) == 0).nonzero(as_tuple=True)[0]
        out = means.clone()
        velocities = torch.zeros_like(means) if calc_vels else None
        if inds.numel():
            local = means.index_select(0, inds)
            transforms = transform[:, :3, :].expand(len(inds), -1, -1)
            out[inds] = transform_points_pairwise(local, transforms)
            if calc_vels:
                linear, angular = self.dynamic_actors.get_velocities(times).reshape(1, 6).split(3, dim=-1)
                local_velocity = torch.cross(angular.expand_as(local), local, dim=-1)
                velocities[inds] = linear + transform_points_pairwise(
                    local_velocity, transforms, with_translation=False
                )
        return out, velocities
