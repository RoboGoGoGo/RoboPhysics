"""Parallel six-degree-of-freedom payloads against planes and prescribed spherical probes."""

import itertools

import torch
import triton
import triton.language as tl


@triton.jit
def _triplet(a, i, mask):
    return (tl.load(a + i, mask, 0.0), tl.load(a + i + 1, mask, 0.0), tl.load(a + i + 2, mask, 0.0))


@triton.jit
def _update(v, w, r, impulse, im, ix, iy, iz):
    x, y, z = impulse
    vx, vy, vz = v
    wx, wy, wz = w
    rx, ry, rz = r
    return (
        (vx + x * im, vy + y * im, vz + z * im),
        (wx + (ry * z - rz * y) * ix, wy + (rz * x - rx * z) * iy, wz + (rx * y - ry * x) * iz),
    )


@triton.jit
def _relative(v, w, r, u):
    vx, vy, vz = v
    wx, wy, wz = w
    rx, ry, rz = r
    ux, uy, uz = u
    return (vx + wy * rz - wz * ry - ux, vy + wz * rx - wx * rz - uy, vz + wx * ry - wy * rx - uz)


@triton.jit
def _solve(
    v0,
    w0,
    inv,
    mass_inv,
    rows,
    impulses,
    n,
    iterations,
    CONTACTS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    lane = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    live = lane < n
    im = tl.load(mass_inv + lane, live, 0.0)
    ix, iy, iz = _triplet(inv, 3 * lane, live)
    v = _triplet(v0, 3 * lane, live)
    w = _triplet(w0, 3 * lane, live)
    for _j in range(iterations):
        for k in range(CONTACTS):
            idx = k * n + lane
            row = idx * 13
            kn = tl.load(rows + row + 9, live, 0.0)
            active = live & (kn > 0.0)
            r = _triplet(rows, row, active)
            nx, ny, nz = _triplet(rows, row + 3, active)
            u = _triplet(rows, row + 6, active)
            kt = tl.load(rows + row + 10, active, 1.0)
            target = tl.load(rows + row + 11, active, 0.0)
            mu = tl.load(rows + row + 12, active, 0.0)
            oldx, oldy, oldz = _triplet(impulses, 3 * idx, active)
            pn = oldx * nx + oldy * ny + oldz * nz
            x, y, z = _relative(v, w, r, u)
            new = tl.maximum(
                0.0, pn + (target - x * nx - y * ny - z * nz) / tl.where(active, kn, 1.0)
            )
            change = new - pn
            v, w = _update(v, w, r, (change * nx, change * ny, change * nz), im, ix, iy, iz)
            x, y, z = _relative(v, w, r, u)
            vn = x * nx + y * ny + z * nz
            tx, ty, tz = oldx - pn * nx, oldy - pn * ny, oldz - pn * nz
            x, y, z = tx - (x - vn * nx) / kt, ty - (y - vn * ny) / kt, tz - (z - vn * nz) / kt
            length = tl.sqrt(x * x + y * y + z * z)
            fac = tl.minimum(1.0, mu * new / tl.maximum(length, 1e-30))
            x, y, z = x * fac, y * fac, z * fac
            v, w = _update(v, w, r, (x - tx, y - ty, z - tz), im, ix, iy, iz)
            tl.store(impulses + 3 * idx, new * nx + x, active)
            tl.store(impulses + 3 * idx + 1, new * ny + y, active)
            tl.store(impulses + 3 * idx + 2, new * nz + z, active)
    for axis in tl.static_range(3):
        tl.store(v0 + 3 * lane + axis, v[axis], live)
        tl.store(w0 + 3 * lane + axis, w[axis], live)


def _rotate(R, x):
    return (R * x[:, None, :]).sum(-1)


def _cross(a, b):
    return torch.linalg.cross(a, b)


class CudaBoxes:
    """One free solid box per independent world. State and input tensors stay on CUDA.

    Assign position, rotation, velocity and angular_momentum before stepping.
    The last three fields of each probe are prescribed world velocities.
    """

    def __init__(
        self,
        mass,
        half_extents,
        *,
        dt=0.002,
        iterations=24,
        friction=0.5,
        floor=0.0,
        floor_friction=0.5,
        gravity=(0.0, 0.0, -9.81),
        radii=(),
        probe_friction=0.8,
        precision="float32",
        device="cuda",
    ):
        if (
            precision not in ("float32", "float64")
            or not 0 < dt < float("inf")
            or type(iterations) is not int
            or iterations < 1
        ):
            raise ValueError("Invalid integration settings")
        if torch.device(device).type != "cuda":
            raise ValueError("Expected CUDA device")
        options = {"device": device, "dtype": getattr(torch, precision)}

        def make(value):
            return torch.as_tensor(value, **options).detach().clone().contiguous()

        mass = make(mass)
        if mass.ndim != 1 or not len(mass):
            raise ValueError("Provide one mass per world")
        n = self.n = len(mass)

        def expand(value, shape):
            x = torch.broadcast_to(make(value), shape).contiguous()
            if not torch.isfinite(x).all():
                raise ValueError("Nonfinite physical input")
            return x

        half = self.half = expand(half_extents, (n, 3))
        self.radii = make(radii)
        self.gravity = expand(gravity, (n, 3))
        self.floor = expand(make(floor).reshape(-1, 1), (n, 1))
        friction = expand(make(friction).reshape(-1, 1), (n, 1))
        if (
            not torch.isfinite(mass).all()
            or (mass <= 0).any()
            or (half <= 0).any()
            or (friction < 0).any()
            or self.radii.ndim != 1
            or (self.radii <= 0).any()
            or not torch.isfinite(self.radii).all()
            or not 0 <= floor_friction < float("inf")
            or not 0 <= probe_friction < float("inf")
        ):
            raise ValueError("Invalid mass, dimensions or surface coefficients")
        self.dt, self.iterations = float(dt), iterations
        self.inverse = 1 / (
            mass[:, None] / 3 * (half.square().roll(1, 1) + half.square().roll(-1, 1))
        )
        self.im = 1 / mass[:, None]
        self._corners = half[:, None] * make(list(itertools.product((-1.0, 1.0), repeat=3)))
        self.identity = make(torch.eye(3))
        self.rotation = self.identity.repeat(n, 1, 1)
        self.probes = torch.zeros((n, len(self.radii), 6), **options)
        self.mu = torch.sqrt(
            friction * make([floor_friction] * 8 + [probe_friction] * len(self.radii))
        )
        for key in ("position", "velocity", "angular_momentum", "force", "torque"):
            setattr(self, key, torch.zeros((n, 3), **options))
        self.impulse = torch.zeros((n, 8 + len(self.radii), 3), **options)
        self.invalid = torch.zeros(n, dtype=torch.bool, device=device)
        self._graph = None

    def transforms(self, out=None):
        """Pack live device poses as (N, 4, 4) matrices for a renderer or controller."""
        if out is None:
            out = self.position.new_empty((self.n, 4, 4))
        if (
            out.shape != (self.n, 4, 4)
            or out.device != self.position.device
            or out.dtype != self.position.dtype
            or not out.is_contiguous()
        ):
            raise ValueError("Expected contiguous pose storage matching the body batch")
        out[:, :3, :3].copy_(self.rotation)
        out[:, :3, 3].copy_(self.position)
        out[:, 3, :] = 0
        out[:, 3, 3] = 1
        return out

    def _contacts(self, v, w):
        R = self.rotation
        n = self.n
        normal = R[:, 2:3, :].expand(-1, 8, -1)
        r = self._corners
        gap = self.position[:, 2:3] - self.floor + (r * normal).sum(-1)
        u = torch.zeros_like(r)
        if len(self.radii):
            center = (self.probes[:, :, :3] - self.position[:, None]) @ R
            diff = center.clamp(-self.half[:, None], self.half[:, None]) - center
            distance = torch.linalg.vector_norm(diff, dim=-1)
            clearance, axis = (self.half[:, None] - center.abs()).min(-1)
            inner_axis = self.identity[axis]
            inward = torch.where(center >= 0, -inner_axis, inner_axis)
            d = torch.where(distance > 1e-14, distance, -clearance)
            direction = torch.where(
                (distance > 1e-14)[..., None], diff / distance.clamp_min(1e-14)[..., None], inward
            )
            r = torch.cat((r, center + 0.5 * (d + self.radii)[..., None] * direction), 1)
            gap = torch.cat((gap, d - self.radii), 1)
            normal = torch.cat((normal, direction), 1)
            u = torch.cat((u, self.probes[:, :, 3:] @ R), 1)
        inv = self.inverse[:, None]
        rotational = (_cross(r, normal).square() * inv).sum(-1)
        kn = self.im + rotational
        kt = 2 * self.im + (r.square() * (inv.roll(1, -1) + inv.roll(-1, -1))).sum(-1) - rotational
        speed = ((v[:, None] + _cross(w[:, None, :], r) - u) * normal).sum(-1)
        active = (gap <= 1e-7) | (gap + self.dt * speed <= 0)
        target = torch.where(gap > 0, -gap, 0.2 * (-gap - 1e-7).clamp_min(0)) / self.dt
        rows = torch.cat([r, normal, u, torch.stack((kn * active, kt, target, self.mu), -1)], -1)
        rows = rows.transpose(0, 1).contiguous()
        impulse = torch.zeros_like(rows[:, :, :3], memory_format=torch.contiguous_format)
        _solve[(triton.cdiv(n, 128),)](
            v,
            w,
            self.inverse,
            self.im,
            rows,
            impulse,
            n,
            self.iterations,
            CONTACTS=len(rows),
            BLOCK=128,
        )
        return impulse.transpose(0, 1) @ R.transpose(1, 2)

    def _advance(self):
        dt = self.dt
        R = self.rotation
        world = self.velocity + dt * (self.gravity + self.im * self.force)
        momentum = self.angular_momentum + dt * self.torque
        free = _rotate(R.transpose(1, 2), world)
        v = free.clone()
        local = _rotate(R.transpose(1, 2), momentum)
        initial = local * self.inverse
        w = initial.clone()
        impulse = self._contacts(v, w)
        world = world + _rotate(R, v - free)
        momentum = momentum + _rotate(R, (w - initial) / self.inverse)
        local = _rotate(R.transpose(1, 2), momentum)
        bound = dt * torch.linalg.vector_norm(local, dim=-1) * self.inverse.amax(-1)
        mid = local
        for _ in range(14 if R.dtype == torch.float64 else 7):
            mid = local + _cross(mid, 0.5 * dt * mid * self.inverse)
        h = 0.5 * dt * mid[:, None, :] * self.inverse[:, None]
        delta = _cross(R, h)
        rot = R + (2 / (1 + h.square().sum(-1, keepdim=True))) * (delta + _cross(delta, h))
        # Re-orthogonalize before float32 roundoff affects long contact sequences.
        x = torch.nn.functional.normalize(rot[:, 0], dim=-1)
        z = torch.nn.functional.normalize(_cross(x, rot[:, 1]), dim=-1)
        rot = torch.stack((x, _cross(z, x), z), 1)
        pos = self.position + dt * world
        bad = (bound > 0.125) | (~torch.isfinite(bound)) | (~torch.isfinite(pos).all(1))
        bad = (
            bad
            | (~torch.isfinite(impulse).all((1, 2)))
            | (~torch.isfinite(self.probes).all((1, 2)))
        )
        self.invalid.logical_or_(bad)
        frame_error = (R @ R.transpose(1, 2) - self.identity).abs().amax((1, 2))
        handedness = (_cross(R[:, 0], R[:, 1]) * R[:, 2]).sum(-1)
        self.invalid.logical_or_((frame_error > 1e-4) | (handedness < 0))
        for state, result in (
            (self.position, pos),
            (self.velocity, world),
            (self.angular_momentum, momentum),
            (self.rotation, rot),
            (self.impulse, impulse),
        ):
            state.copy_(
                torch.where(self.invalid.reshape((-1,) + (1,) * (state.ndim - 1)), state, result)
            )

    @torch.no_grad()
    def step(self, *, check=True):
        """Advance once. Invalid worlds stop at their last state until explicitly reset."""
        with torch.cuda.device(self.position.device):
            if self._graph is None:
                self._advance()
            else:
                self._graph.replay()
            if check and self.invalid.any():
                raise FloatingPointError(
                    "Invalid world or angular step above 0.125. Check inputs and reduce dt"
                )
        return self.impulse

    @torch.no_grad()
    def capture(self):
        """Capture one step without advancing. Update input tensors in place after capture."""
        with torch.cuda.device(self.position.device):
            stream = torch.cuda.Stream()
            stream.wait_stream(torch.cuda.current_stream())
            state = [
                self.position,
                self.rotation,
                self.velocity,
                self.angular_momentum,
                self.impulse,
                self.invalid,
            ]
            with torch.cuda.stream(stream):
                before = [x.clone() for x in state]
                self._advance()
                for x, y in zip(state, before, strict=True):
                    x.copy_(y)
            torch.cuda.current_stream().wait_stream(stream)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=stream):
                self._advance()
            self._graph = graph
