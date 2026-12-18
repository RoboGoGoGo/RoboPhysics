"""Generalized Maxwell branches in material coordinates for tetrahedral solids."""

from dataclasses import dataclass
from math import expm1, isfinite


@dataclass(frozen=True)
class Maxwell:
    """Transient shear and bulk increments (Pa) with relaxation time tau (s).

    Each branch is a quadratic spring in Green strain in series with a
    dashpot. Use for moderate strains. The parallel equilibrium spring is
    supplied separately by the body's Elastic material.
    """

    tau: float
    shear: float
    bulk: float = 0.0

    def __post_init__(self):
        if not (
            0 < self.tau < float("inf")
            and min(self.shear, self.bulk) >= 0
            and 0 < self.shear + self.bulk < float("inf")
        ):
            raise ValueError("Expected positive relaxation time and nonnegative moduli")

    def _stress(self, r, eye):
        # Second Piola stress conjugate to the recoverable material strain r.
        trace = r.diagonal(0, -2, -1).sum(-1)
        return 2 * self.shear * r + (self.bulk - 2 * self.shear / 3) * trace[..., None, None] * eye

    def _weights(self, dt):
        """Exponential update and integrated quadratic loss over a linear ramp."""
        h = dt / self.tau
        if not isfinite(h):
            raise ValueError("Relaxation rate out of range")
        a = -expm1(-h)
        if h < 1e-3:
            # Series avoid subtracting nearly equal numbers at slow relaxation.
            b = h * (0.5 + h * (-1 / 6 + h * (1 / 24 - h / 120)))
            z = h * (1 / 3 + h * (-1 / 4 + h * (7 / 60 - h / 24)))
        else:
            b = 1 - a / h
            z = (b - 0.5 * a * (a / h)) / h
        return a, b, a * (1 - 0.5 * a), 0.5 * a * (1 - b), z


def _green(F, eye):
    return 0.5 * (F.swapaxes(-2, -1) @ F - eye)


def _inner(a, b):
    return (a * b).sum((-2, -1))


def _transient(F, branches, history, eye):
    """Return additional first Piola stress and stored energy density."""
    strain = _green(F, eye)
    stress = energy = 0.0
    for j, branch in enumerate(branches):
        r = strain - history[..., j, :, :, :]
        s = branch._stress(r, eye)
        stress = stress + s
        energy = energy + 0.5 * _inner(s, r)
    return F @ stress, energy


def _relax(F, next_F, branches, history, eye, dt, xp):
    """Exact local update for linear interpolation of Green strain.

    Between endpoints r(s) = exp(-s) r0 + (1-exp(-s)) change / h,
    with s = t / tau and 0 <= s <= h. Integrate r:C:r in s for
    dissipation rather than attributing integration error to the material.
    """
    strain = _green(F, eye)
    change = _green(next_F, eye) - strain
    updated = []
    loss = 0.0
    for j, branch in enumerate(branches):
        a, b, x, y, z = branch._weights(dt)
        q = history[..., j, :, :, :]
        r = strain - q
        updated.append(q + a * r + b * change)
        sr, sc = branch._stress(r, eye), branch._stress(change, eye)
        loss = loss + x * _inner(r, sr) + 2 * y * _inner(r, sc) + z * _inner(change, sc)
    return xp.stack(updated, -4), loss.clip(min=0)


def _held_stress(F, branches, history, eye, duration):
    """Mean transient first Piola stress during a fixed-strain interval."""
    strain = _green(F, eye)
    stress = 0.0
    for j, branch in enumerate(branches):
        h = duration / branch.tau
        scale = -expm1(-h) / h if h else 1.0
        stress = stress + scale * branch._stress(strain - history[j], eye)
    return F @ stress
