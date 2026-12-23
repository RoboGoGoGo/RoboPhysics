"""Optional single-warp sequential-impulse kernel for small dense robot systems."""

import numpy as np
import torch
import triton
import triton.language as tl


@triton.jit
def _pgs(
    V,
    J,
    R,
    C,
    P,
    Inv,
    Limits,
    Stops,
    Twist,
    Spin,
    lanes,
    rows,
    iters,
    extra,
    W: tl.constexpr,
    B: tl.constexpr,
    N: tl.constexpr,
    PATCH: tl.constexpr,
):
    lane = tl.program_id(0)
    col = tl.arange(0, B)
    velocity = tl.load(V + lane * W + col, col < W, 0.0)
    for _iteration in range(iters + extra):
        for row in range(tl.where(_iteration < iters, rows, 0)):
            i = row * lanes + lane
            c = C + i * 10
            if tl.load(c + 3) > 0:
                base = i * 3 * W
                jx = tl.load(J + base + col, col < W, 0.0)
                jy = tl.load(J + base + W + col, col < W, 0.0)
                jz = tl.load(J + base + 2 * W + col, col < W, 0.0)
                rx = tl.load(R + base + 3 * col, col < W, 0.0)
                ry = tl.load(R + base + 3 * col + 1, col < W, 0.0)
                rz = tl.load(R + base + 3 * col + 2, col < W, 0.0)
                nx = tl.load(c)
                ny = tl.load(c + 1)
                nz = tl.load(c + 2)
                px = tl.load(P + 3 * i)
                py = tl.load(P + 3 * i + 1)
                pz = tl.load(P + 3 * i + 2)
                pn = nx * px + ny * py + nz * pz
                speed = (
                    nx * tl.sum(jx * velocity, 0)
                    + ny * tl.sum(jy * velocity, 0)
                    + nz * tl.sum(jz * velocity, 0)
                )
                target = tl.load(c + 4)
                inv_n = tl.load(c + 5)
                inv_t = tl.load(c + 6)
                mu = tl.load(c + 7)
                softness = tl.load(c + 8)
                suction = tl.load(c + 9)
                new = tl.maximum(-suction, pn + (target - speed - softness * pn) * inv_n)
                velocity = velocity + (new - pn) * (rx * nx + ry * ny + rz * nz)
                sx = tl.sum(jx * velocity, 0)
                sy = tl.sum(jy * velocity, 0)
                sz = tl.sum(jz * velocity, 0)
                sn = nx * sx + ny * sy + nz * sz
                tx = px - pn * nx
                ty = py - pn * ny
                tz = pz - pn * nz
                fx = tx - inv_t * (sx - sn * nx)
                fy = ty - inv_t * (sy - sn * ny)
                fz = tz - inv_t * (sz - sn * nz)
                length = tl.sqrt(fx * fx + fy * fy + fz * fz)
                scale = tl.minimum(1.0, mu * (new + suction) / tl.where(length > 0, length, 1.0))
                if PATCH:
                    # Shared Coulomb budget for slip and pad spin. Same
                    # mass-metric projection as _batch_contact._project_patch.
                    patch = Twist + i * (2 * W + 1)
                    ks = tl.load(patch + 2 * W)
                    if ks > 0:
                        omega = tl.load(patch + col, col < W, 0.0)
                        response_spin = tl.load(patch + W + col, col < W, 0.0)
                        prior = tl.load(Spin + i)
                        moment = prior - tl.sum(omega * velocity, 0) / ks
                        limit = mu * (new + suction)
                        safe = tl.where(limit > 0.0, limit, 1.0)
                        kt = 1.0 / tl.where(inv_t > 0.0, inv_t, 1.0)
                        lam = tl.maximum(
                            0.0,
                            tl.maximum(
                                kt * (length / safe - 1.0), ks * (tl.abs(moment) / safe - 1.0)
                            ),
                        )
                        # Each program owns one world. End Newton iterations
                        # independently as soon as the update becomes zero.
                        remaining = 12
                        while remaining > 0:
                            x = length * (kt / (kt + lam))
                            y = moment * ks / (ks + lam)
                            err = x * x + y * y - safe * safe
                            denom = x * x / (kt + lam) + y * y / (ks + lam)
                            update = (limit > 0.0) & (err > 1.0e-12 * safe * safe)
                            remaining = tl.where(update, remaining - 1, 0)
                            lam = lam + tl.where(
                                update,
                                0.5 * err / tl.where(denom > 0.0, denom, 1.0),
                                0.0,
                            )
                        scale = kt / (kt + lam)
                        turn = moment * ks / (ks + lam)
                        mag = tl.sqrt((scale * length) * (scale * length) + turn * turn + 1.0e-40)
                        correction = tl.minimum(1.0, limit / mag)
                        scale = scale * correction
                        turn = turn * correction
                        velocity = velocity + response_spin * (turn - prior)
                        tl.store(Spin + i, turn)
                velocity = (
                    velocity
                    + rx * (scale * fx - tx)
                    + ry * (scale * fy - ty)
                    + rz * (scale * fz - tz)
                )
                tl.store(P + 3 * i, nx * new + scale * fx)
                tl.store(P + 3 * i + 1, ny * new + scale * fy)
                tl.store(P + 3 * i + 2, nz * new + scale * fz)
        for j in range(N):
            index = j * lanes + lane
            old = tl.load(Stops + index)
            response = tl.load(Inv + lane * W * W + col * W + j, col < W, 0.0)
            k = tl.load(Inv + lane * W * W + j * W + j)
            free = tl.sum(tl.where(col == j, velocity, 0.0), 0) - k * old
            lo = tl.load(Limits + 2 * index)
            hi = tl.load(Limits + 2 * index + 1)
            impulse = (tl.maximum(lo, tl.minimum(hi, free)) - free) / k
            velocity = velocity + response * (impulse - old)
            tl.store(Stops + index, impulse)
    tl.store(V + lane * W + col, velocity, col < W)


def solve(s, velocity, inverse, rows, bounds, initial=None):
    z = s.batch._zero

    def field(x):
        return z + float(x) if np.isscalar(x) else x

    jac = torch.stack([r[0] for r in rows])
    response = torch.stack([r[1] for r in rows])
    data = torch.stack(
        [torch.stack([*n.unbind(-1), *map(field, params)], -1) for _, _, n, *params in rows]
    )
    impulses = (
        torch.zeros_like(data[:, :, :3], memory_format=torch.contiguous_format)
        if initial is None
        else initial.contiguous()
    )
    if bounds:
        limits = torch.stack([torch.stack((lo, hi), -1) for _, lo, hi, _ in bounds])
        stops = z.new_zeros((len(bounds), len(z)))
    else:
        limits = stops = z
    if s.twists:
        twist = z.new_zeros((len(rows), len(z), 2 * s.width + 1))
        spin = z.new_zeros((len(rows), len(z)))
        for i, (axis, direction, k) in s.twists.items():
            twist[i] = torch.cat((axis, direction, k[:, None]), 1)
    else:
        twist = spin = z
    passes = s.iterations
    while passes:
        _pgs[(len(z),)](
            velocity,
            jac,
            response,
            data,
            impulses,
            inverse,
            limits,
            stops,
            twist,
            spin,
            len(z),
            len(rows),
            passes,
            s.batch._stop_passes,
            s.width,
            triton.next_power_of_2(s.width),
            len(bounds),
            bool(s.twists),
            num_warps=1,
        )
        if s.budget is None:
            break
        # Reduce all rows together, reusing the packed kernel inputs.
        errors = s.correction(
            velocity,
            jac,
            data[..., :3],
            data[..., 3] > 0,
            data[..., 4],
            data[..., 5],
            data[..., 8],
            data[..., 9],
            impulses,
        )
        passes = s.more_passes(errors.amax(0))
    s.batch._bad |= ~torch.isfinite(impulses).all((0, 2))
    for record, impulse in zip(s.records, impulses, strict=True):
        record.impulse[:] = impulse
    if s.twists:
        s.batch._bad |= ~torch.isfinite(spin).all(0)
        for i in s.twists:
            s.records[i].spin_impulse[:] = s.lever * spin[i]
    return velocity
