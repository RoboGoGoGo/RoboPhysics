"""Independent CUDA worlds sharing tetrahedral connectivity and material."""

import numpy as np
import torch

from ._cuda_batch import Batch
from .arm import _array
from .elastic import SoftBody, _edges, _response
from .viscoelastic import _relax, _transient


class CudaElastic(Batch):
    def __init__(
        self,
        body,
        worlds,
        dt,
        *,
        gravity=(0, 0, -9.81),
        floor=-np.inf,
        friction=0.5,
        precision="float32",
        device="cuda",
    ):
        if (
            not isinstance(body, SoftBody)
            or body.fracture is not None
            or not dt <= body.max_dt
            or not floor < np.inf
            or not 0 <= friction < np.inf
        ):
            raise ValueError("Invalid soft body or integration settings")
        super().__init__(worlds, dt, precision, device)
        self.material = body.material
        self.floor, self.friction = float(floor), float(friction)
        self.gravity = self._repeat(_array(gravity, (3,)))
        self.cells = torch.tensor(body.cells, device=device)
        self.volume = self._tensor(body.volume[:, None, None])
        self.mass = self._tensor(body.mass[:, None])
        self.inverse = self._tensor(body.inverse)
        self.x, self.v, self.targets = [self._repeat(x) for x in (body.x, body.v, body.targets)]
        self.pinned = self._repeat(body.pinned).bool()
        self.forces = torch.zeros_like(self.x)
        self.reaction = self._repeat(body.reaction)
        self._state = [self.x, self.v, self.reaction]
        self.branches = body.branches
        if self.branches:
            self.eye = self._tensor(np.eye(3))
            self.relaxed_strain = self._repeat(body.relaxed_strain)
            self.dissipated = self._repeat([body.dissipated])
            self._state.extend([self.relaxed_strain, self.dissipated])

    def _couple(self, x, v):
        return x, v, ()

    def _advance(self):
        F = _edges(self.x[:, self.cells]) @ self.inverse
        P, _, valid = _response(F, self.material, torch)
        if self.branches:
            extra, _ = _transient(F, self.branches, self.relaxed_strain, self.eye)
            P = P + extra
        loads = -self.volume * (self.inverse @ P.transpose(-2, -1))
        nodal = torch.cat((-loads.sum(2, keepdim=True), loads), 2)
        force = self.forces.index_add(1, self.cells.flatten(), nodal.flatten(1, 2))
        free = self.v + self.dt * (self.gravity[:, None] + force / self.mass)
        v = free
        if np.isfinite(self.floor):
            delta = ((self.floor - self.x[:, :, 2]) / self.dt - v[:, :, 2]).clamp_min(0)
            speed = torch.linalg.vector_norm(v[:, :, :2], dim=-1)
            factor = (1 - self.friction * delta / speed.clamp_min(1e-30)).clamp_min(0)
            v = torch.cat((v[:, :, :2] * factor[:, :, None], (v[:, :, 2] + delta)[:, :, None]), 2)
        v = torch.where(self.pinned[:, :, None], (self.targets - self.x) / self.dt, v)
        x = torch.where(self.pinned[:, :, None], self.targets, self.x + self.dt * v)
        x, v, extra_state = self._couple(x, v)
        next_F = _edges(x[:, self.cells]) @ self.inverse
        stress, energy, ok = _response(next_F, self.material, torch)
        ok = ok & torch.isfinite(energy) & torch.isfinite(stress).all((-2, -1))
        state = [x, v, self.mass * (v - free)]
        if self.branches:
            history, loss = _relax(
                F, next_F, self.branches, self.relaxed_strain, self.eye, self.dt, torch
            )
            state.extend([history, self.dissipated + loss @ self.volume[:, :, 0]])
        self._publish(~(valid & ok).all(1), *state, *extra_state)
