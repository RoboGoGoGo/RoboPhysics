"""Linear vibration, inductive drives and lossless reciprocal transducers."""

import numpy as np

from .arm import _array


def connections(size, links):
    """Assemble a symmetric matrix from (i, j, coefficient) pairs.

    Use j=None for a spring or damper to ground. Parallel links add.
    """
    if type(size) is not int or size < 1:
        raise ValueError("Expected a positive number of coordinates")
    matrix = np.zeros((size, size))
    for i, j, coefficient in links:
        if (
            type(i) is not int
            or not 0 <= i < size
            or (j is not None and (type(j) is not int or not 0 <= j < size or i == j))
            or not 0 <= coefficient < np.inf
        ):
            raise ValueError("Invalid link index or coefficient")
        matrix[i, i] += coefficient
        if j is not None:
            matrix[j, j] += coefficient
            matrix[i, j] -= coefficient
            matrix[j, i] -= coefficient
    return matrix


def _matrix(values, size, name):
    if values is None:
        values = np.zeros(size)
    data = np.asarray(values)
    if data.dtype.kind not in "iuf":
        raise ValueError(f"Expected real {name} coefficients")
    if data.ndim == 1:
        data = np.diag(data)
    data = _array(data, (size, size)).copy()
    sign = -1 if name == "coupling" else 1
    if not np.allclose(data, sign * data.T, rtol=1e-13, atol=0):
        raise ValueError(f"Invalid {name} symmetry")
    data = 0.5 * data + sign * 0.5 * data.T
    if name != "coupling":
        lam = np.linalg.eigvalsh(data)
        tolerance = 16 * size * np.finfo(float).eps * abs(lam[-1])
        if (name == "mass" and lam[0] <= 0) or lam[0] < -tolerance or (data.diagonal() < 0).any():
            raise ValueError(f"Invalid {name} spectrum")
    data.flags.writeable = False
    return data


class Oscillator:
    """Small linear systems with M q'' + (D + G) q' + K q = f in SI units.

    Supply square matrices or their diagonals. M must be positive definite,
    D and K positive semidefinite and G skew-symmetric. q and v are mutable
    initial conditions. A charge coordinate has current as its rate, inductance
    as mass, resistance as damping and inverse capacitance as stiffness.
    """

    def __init__(self, mass, stiffness=None, damping=None, *, coupling=None):
        shape = np.shape(mass)
        if not shape or not shape[0]:
            raise ValueError("Expected one or more masses")
        n = self.size = shape[0]
        self.mass = _matrix(mass, n, "mass")
        self.stiffness = _matrix(stiffness, n, "stiffness")
        self.damping = _matrix(damping, n, "damping")
        self.coupling = _matrix(coupling, n, "coupling")
        self.q = np.zeros(n)
        self.v = np.zeros(n)
        self.work = 0.0
        self.dissipated = 0.0
        self._dt = None
        self._update = None

    def energy(self):
        """Mechanical and electrical stored energy in joules."""
        return 0.5 * float(self.v @ self.mass @ self.v + self.q @ self.stiffness @ self.q)

    def step(self, dt, force=None):
        """Advance by implicit midpoint and return rates at the midpoint.

        The force vector, including prescribed voltages, is held over the
        interval. Work and dissipation use these same midpoint rates.
        """
        if not 0 < dt < np.inf:
            raise ValueError("Expected a positive finite timestep")
        f = np.zeros(self.size) if force is None else _array(force, (self.size,))
        h = 0.5 * dt
        if self._dt != dt:
            # Eliminate midpoint displacement q + h v_mid. Factor only when
            # the step changes. The resulting map acts on [q, v, f].
            lhs = self.mass + h * (self.damping + self.coupling + h * self.stiffness)
            rhs = np.hstack((-h * self.stiffness, self.mass, h * np.eye(self.size)))
            self._update = np.linalg.solve(lhs, rhs)
            self._dt = dt
        mid = self._update @ np.concatenate((self.q, self.v, f))
        q = self.q + dt * mid
        v = 2 * mid - self.v
        work = self.work + dt * float(mid @ f)
        loss = self.dissipated + dt * float(mid @ self.damping @ mid)
        if not (np.isfinite(q).all() and np.isfinite(v).all() and np.isfinite([work, loss]).all()):
            raise FloatingPointError("Non-finite oscillator step")
        self.q[:], self.v[:] = q, v
        self.work, self.dissipated = work, loss
        return mid

    def modes(self):
        """Frequencies in Hz and mass-normalized columns for M and K alone."""
        L = np.linalg.cholesky(self.mass)
        left = np.linalg.solve(L, self.stiffness)
        values, basis = np.linalg.eigh(np.linalg.solve(L, left.T).T)
        values[values < 16 * self.size * np.finfo(float).eps * values[-1]] = 0.0
        return np.sqrt(np.maximum(0, values)) / (2 * np.pi), np.linalg.solve(L.T, basis)

    def response(self, frequency, force):
        """Complex displacement for a peak force phasor using exp(+i ω t)."""
        f = np.asarray(force, dtype=complex)
        if not 0 <= frequency < np.inf or f.shape != (self.size,) or not np.isfinite(f).all():
            raise ValueError("Expected a finite frequency and one phasor per coordinate")
        omega = 2 * np.pi * frequency
        impedance = (
            self.stiffness - omega**2 * self.mass + 1j * omega * (self.damping + self.coupling)
        )
        try:
            return np.linalg.solve(impedance, f)
        except np.linalg.LinAlgError as exc:
            raise ValueError("Singular frequency response") from exc
