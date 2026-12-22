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
        iterations=12,
        fragment_capacity=None,
        device="cuda",
    ):
        if (
            not isinstance(body, SoftBody)
            or type(iterations) is not int
            or iterations < 1
            or (
                fragment_capacity is not None
                and (
                    type(fragment_capacity) is not int
                    or fragment_capacity < 1
                    or body.fracture is None
                )
            )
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

        self.iterations = iterations
        self.fracture = None
        if body.fracture is not None:
            from ._cuda_fracture import Interfaces

            self.fracture = Interfaces(self, body, fragment_capacity)
            self._state.extend([self.fracture.intact, self.fracture.traction])
            self._diagnostics.append(self.fracture.candidate_count)
        self._remainder = None
        if self.dtype == torch.float32:
            self._remainder = torch.zeros_like(self.x)
            self._state.append(self._remainder)
        self._remember(self.targets, self.forces, self.pinned)

    def _couple(self, x, v, disp, fracture):
        if fracture is not None:
            from ._cuda_surface import project

            disp = disp.contiguous()
            project(
                disp,
                fracture.rows,
                self.iterations,
                floor_rows=x.shape[1] if np.isfinite(self.floor) else 0,
            )
            motion = fracture.expand(disp)
            x = self.x + motion
            v = motion / self.dt
        return x, v, ()

    def _gradient(self, x, remainder):
        edges = _edges(x[:, self.cells])
        if remainder is not None:
            edges = edges + _edges(remainder[:, self.cells])
        return edges @ self.inverse

    def _advance(self):
        F = self._gradient(self.x, self._remainder)
        P, _, valid = _response(F, self.material, torch)
        if self.branches:
            extra, _ = _transient(F, self.branches, self.relaxed_strain, self.eye)
            P = P + extra
        loads = -self.volume * (self.inverse @ P.transpose(-2, -1))
        nodal = torch.cat((-loads.sum(2, keepdim=True), loads), 2)
        force = self.forces.index_add(1, self.cells.flatten(), nodal.flatten(1, 2))
        free = self.v + self.dt * (self.gravity[:, None] + force / self.mass)
        v = free
        if self.fracture is None and np.isfinite(self.floor):
            delta = ((self.floor - self.x[:, :, 2]) / self.dt - v[:, :, 2]).clamp_min(0)
            speed = torch.linalg.vector_norm(v[:, :, :2], dim=-1)
            factor = (1 - self.friction * delta / speed.clamp_min(1e-30)).clamp_min(0)
            v = torch.cat((v[:, :, :2] * factor[:, :, None], (v[:, :, 2] + delta)[:, :, None]), 2)
        v = torch.where(self.pinned[:, :, None], (self.targets - self.x) / self.dt, v)
        # Pass motion explicitly. Subtracting two rounded world positions
        # would erase velocity when a step is smaller than one position ULP.
        disp = torch.where(self.pinned[..., None], self.targets - self.x, self.dt * v)
        fracture = None
        if self.fracture is not None:
            disp, fracture = self.fracture.prepare(self, disp)
        x = torch.where(self.pinned[..., None], self.targets, self.x + disp)
        x, v, extra_state = self._couple(x, v, disp, fracture)
        remainder = None
        if self._remainder is not None:
            # Carry the lost part of each addition to the next step. Driven
            # corners land exactly on their targets and discard any old carry.
            fixed = self.pinned if fracture is None else fracture.inverse == 0
            step = self.dt * v + self._remainder
            x = torch.where(fixed[..., None], x, self.x + step)
            remainder = torch.where(fixed[..., None], 0.0, step - (x - self.x))
        next_F = self._gradient(x, remainder)
        stress, energy, ok = _response(next_F, self.material, torch)
        ok = ok & torch.isfinite(energy) & torch.isfinite(stress).all((-2, -1))
        state = [x, v, self.mass * (v - free)]
        if self.branches:
            history, loss = _relax(
                F, next_F, self.branches, self.relaxed_strain, self.eye, self.dt, torch
            )
            state.extend([history, self.dissipated + loss @ self.volume[:, :, 0]])
        if self.fracture is not None:
            if self.branches:
                stress = (
                    stress + _transient(next_F, self.branches, self.relaxed_strain, self.eye)[0]
                )
            state.extend(self.fracture.failure(x, next_F, stress))
        if remainder is not None:
            state.append(remainder)
        self._publish(~(valid & ok).all(1), *state, *extra_state)
