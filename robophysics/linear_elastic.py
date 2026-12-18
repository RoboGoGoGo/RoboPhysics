"""Optional small-strain static and modal analysis on a SoftBody rest mesh."""

import numpy as np

from .arm import _array
from .elastic import SoftBody


def stiffness(body):
    """Assemble the fully relaxed tangent of minus internal force at rest, in N/m."""
    from scipy.sparse import coo_matrix

    if not isinstance(body, SoftBody):
        raise ValueError("Expected a SoftBody")
    G = body.inverse
    gradients = np.concatenate((-G.sum(axis=1, keepdims=True), G), axis=1)
    mu = body.material.shear
    lam = body.material.bulk - 2 * mu / 3
    # Element blocks K_ai,bj with node indices a,b and axes i,j.
    pair = np.einsum("eai,ebj->eaibj", gradients, gradients)
    local = lam * pair + mu * pair.swapaxes(2, 4)
    local += mu * np.einsum("eab,ij->eaibj", gradients @ gradients.swapaxes(1, 2), np.eye(3))
    local = local.reshape(-1, 12, 12) * body.volume[:, None, None]
    dofs = (body.cells[:, :, None] * 3 + np.arange(3)).reshape(-1, 12)
    n = body.rest.size
    return coo_matrix(
        (local.ravel(), (np.repeat(dofs, 12), np.tile(dofs, (1, 12)).ravel())), shape=(n, n)
    ).tocsr()


class LinearSolid:
    """Snapshot of rest stiffness, lumped mass and constrained coordinates.

    Pass a boolean (nodes,3) mask to fix individual directions. By default
    all three directions of each pinned node are fixed. No contact, gravity,
    deformed positions or pre-stress are inferred from the dynamic state.
    """

    def __init__(self, body, fixed=None):
        from scipy.sparse.linalg import splu

        self.K = stiffness(body)
        self.shape = body.rest.shape
        if fixed is None:
            fixed = np.broadcast_to(body.pinned[:, None], self.shape)
        fixed = np.asarray(fixed)
        if fixed.shape != self.shape or fixed.dtype.kind != "b" or fixed.sum() < 6 or fixed.all():
            raise ValueError("Expected a supported mesh with free coordinates")
        self.free = (~fixed).ravel()
        self.mass = np.repeat(body.mass, 3)[self.free]
        self.matrix = self.K[self.free][:, self.free].tocsc()
        try:
            self.factor = splu(self.matrix)
        except RuntimeError as exc:
            raise ValueError("Unconstrained rigid motion") from exc
        pivots = np.abs(self.factor.U.diagonal())
        if pivots.min() <= 1e-12 * pivots.max():
            raise ValueError("Insufficient supports or ill-conditioned mesh")

    def solve(self, forces, *, prescribed=None):
        """Return displacement (m) and support force on the body (N)."""
        f = _array(forces, self.shape).ravel()
        u = np.zeros(len(f))
        if prescribed is not None:
            bc = _array(prescribed, self.shape).ravel()
            u[~self.free] = bc[~self.free]
        u[self.free] = self.factor.solve((f - self.K @ u)[self.free])
        reaction = self.K @ u - f
        reaction[self.free] = 0.0
        return u.reshape(self.shape), reaction.reshape(self.shape)

    def modes(self, count=1):
        """Return positive frequencies (Hz) and mass-normalized mode shapes."""
        from scipy.sparse import diags
        from scipy.sparse.linalg import LinearOperator, eigsh

        n = len(self.mass)
        if type(count) is not int or count < 1 or count >= n:
            raise ValueError("Expected fewer modes than free coordinates")
        inverse = LinearOperator((n, n), matvec=self.factor.solve, dtype=float)
        # A seeded, nonsymmetric starting vector excites all polarizations.
        freq2, vectors = eigsh(
            self.matrix,
            k=count,
            M=diags(self.mass),
            sigma=0.0,
            which="LM",
            OPinv=inverse,
            v0=np.random.default_rng(0).normal(size=n),
        )
        if np.any(freq2 <= 0):
            raise ValueError("Non-positive mode. Check supports")
        shapes = np.zeros((count, len(self.free)))
        shapes[:, self.free] = vectors.T
        return np.sqrt(freq2) / (2 * np.pi), shapes.reshape(count, *self.shape)
