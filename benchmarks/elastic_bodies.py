"""Compare elastic boundary conditions and mesh refinement with independent checks."""

import argparse
import json
from pathlib import Path

import numpy as np

from robophysics.elastic import Elastic, SoftBody
from robophysics.linear_elastic import LinearSolid


def beam(n, split):
    """Square cantilever with transverse traction on its free end."""
    L, side, load = 0.24, 0.03, 0.001
    material = Elastic(750, 16000, 45000)
    body = SoftBody.block((L, side, side), (8 * n, n, n), material, split=split)
    body.pinned[:] = body.rest[:, 0] == 0
    tip = body.rest[:, 0] == L
    # Equal traction, integrated over each exterior triangle.
    faces, _ = body.surface
    end = faces[tip[faces].all(1)]
    a, b, c = body.rest[end].transpose(1, 0, 2)
    area = np.linalg.norm(np.cross(b - a, c - a), axis=1) / 2
    weights = np.zeros(len(body.x))
    np.add.at(weights, end, area[:, None] / (3 * area.sum()))
    f = np.zeros_like(body.x)
    f[:, 2] = -load * weights
    model = LinearSolid(body)
    u, reaction = model.solve(f)
    frequencies, _ = model.modes(2)
    flex = material.young * side**4 / 12
    reference = load * L**3 / (3 * flex)
    mode = 1.8751040687**2 / (2 * np.pi * L**2) * np.sqrt(flex / (material.density * side**2))
    mean = weights @ u
    if np.linalg.norm(reaction.sum(0) + f.sum(0)) > 1.0e-9:
        raise ArithmeticError("Support force imbalance")
    return {
        "split": split,
        "across": n,
        "cells": len(body.cells),
        "down_mm": -mean[2] * 1e3,
        "side_mm": mean[1] * 1e3,
        "modes_Hz": frequencies.tolist(),
        "beam_theory_mm": reference * 1e3,
        "beam_theory_Hz": mode,
    }


def compression(n, law, bonded, stretch=0.85):
    """Shorten a 40 mm cube along Z. Compare sliding and bonded faces."""
    from scipy.optimize import minimize

    side = 0.04
    m = {
        "rubber": Elastic(750, 16000, 45000),
        "matched": Elastic(450, 6000, 10000),
        "foam": Elastic.blatz_ko(450, 6000),
    }[law]
    body = SoftBody.block((side,) * 3, (n,) * 3, m, split="alternating")
    ends = (body.rest[:, 2] == 0) | (body.rest[:, 2] == side)
    fixed = np.zeros_like(body.x, dtype=bool)
    fixed[ends, 2] = True
    if bonded:
        fixed[ends] = True
    else:
        # Remove only rigid motions. One corner and a second point on X
        # set the origin and direction of the in-plane coordinate system.
        fixed[0, :] = True
        fixed[(body.rest == [side, 0, 0]).all(1), 1] = True
    body.x[:, 2] *= stretch
    initial = body.x.copy()

    def objective(u):
        body.x[~fixed] = initial[~fixed] + u * side
        F = body.gradients()
        if np.any(np.linalg.det(F) <= 0):
            return np.inf, np.zeros_like(u)
        return body.energy(), -side * body.internal_forces()[~fixed]

    result = minimize(
        objective,
        np.zeros((~fixed).sum()),
        jac=True,
        method="L-BFGS-B",
        options={"maxiter": 1500, "ftol": 1.0e-15, "gtol": 1.0e-11, "maxls": 50},
    )
    objective(result.x)
    force = body.internal_forces()
    residual = abs(force[~fixed]).max()
    if not result.success or residual > 1.0e-5:
        raise ArithmeticError(f"Unresolved compression equilibrium: {residual} N")
    upper = body.rest[:, 2] == side
    support = force[upper, 2].sum()
    fields = body.fields()
    if law == "foam" and not bonded:
        # Zero transverse stress gives lateral stretch a^(-1/4).
        exact = m.shear * side**2 * (stretch**-3 - stretch**-0.5)
        if abs(support - exact) > 1.0e-4:
            raise ArithmeticError("Foam force differs from homogeneous compression")
    return {
        "law": law,
        "stretch": stretch,
        "bonded": bonded,
        "across": n,
        "force_N": support,
        "energy_mJ": body.energy() * 1000,
        "volume_ratio": np.average(fields.volume_ratio, weights=body.volume),
        "peak_von_mises_kPa": fields.von_mises.max() / 1000,
        "free_residual_N": residual,
    }


def study(quick=False):
    return {
        "beam": [
            beam(n, s)
            for n in ((2, 4) if quick else (1, 2, 4, 6, 8))
            for s in ("diagonal", "alternating")
        ],
        "compression": [
            compression(n, law, bonded)
            for n in ((2, 4) if quick else (2, 4, 6, 8))
            for law in ("rubber", "matched", "foam")
            for bonded in (False, True)
        ],
        "matched_stiffness": [
            compression(4, law, False, stretch)
            for stretch in ((0.95, 0.75) if quick else (0.99, 0.95, 0.90, 0.85, 0.80, 0.75, 0.70))
            for law in ("matched", "foam")
        ],
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    data = json.dumps(study(args.quick), indent=2, allow_nan=False) + "\n"
    if args.output:
        args.output.write_text(data, encoding="utf8")
    else:
        print(data, end="")
