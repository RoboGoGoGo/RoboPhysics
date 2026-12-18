"""Conservative, unilateral particle contact with elastic and viscoelastic solids."""

import unittest

import numpy as np
from test_elastic_contact import ZERO, slider

from robophysics.contact import Sphere, step_elastic
from robophysics.elastic import Elastic, Maxwell, SoftBody
from robophysics.liquid import Liquid

DT = 0.0001


def pad(shift=ZERO, branches=()):
    return SoftBody.block(
        (0.04, 0.04, 0.02),
        (2, 2, 2),
        Elastic(900, 7500, 18000),
        split="alternating",
        branches=branches,
        origin=np.add([0.04, 0.04, 0.06], shift),
    )


def water(x, tau=0):
    return Liquid(x, 0.005**3, (14, 14, 14), 0.01, tensile_limit=1000, residual_time=tau)


def momentum(w, b):
    return w.mass * w.v.mean(0) + b.mass @ b.v


def angular(w, b):
    g = w.gradient
    spin = g[:, [2, 0, 1], [1, 2, 0]] - g[:, [1, 2, 0], [2, 0, 1]]
    return w.mass * (np.cross(w.x, w.v) + w.dx**2 / 4 * spin).mean(0) + b.mass @ np.cross(b.x, b.v)


class WetElasticTests(unittest.TestCase):
    def test_exact_effective_mass_at_triangle_centroid(self):
        for shift in (ZERO, (0.003, 0.005, 0.0099)):
            for tau in (0, 0.002):
                b = pad(shift)
                faces = b.surface[0]
                face = faces[np.flatnonzero((b.x[faces, 2] == b.x[:, 2].max()).all(1))[0]]
                center = b.x[face].mean(0)
                w = water([center + [0, 0, 0.0025]], tau)
                w.v[0] = (0.1, 0.0, -0.35)
                p0, L0 = momentum(w, b), angular(w, b)
                expected = 0.35 / (1 / w.mass + np.sum(1 / b.mass[face]) / 9)
                support = b.step(DT, gravity=ZERO, liquid=w)
                np.testing.assert_allclose(support, 0, atol=1e-15)
                np.testing.assert_allclose(b.liquid_impulses[face, 2], -expected / 3, atol=1e-15)
                np.testing.assert_allclose(b.liquid_impulses.sum(0), [0, 0, -expected], atol=1e-15)
                np.testing.assert_allclose(w.v[0, :2], [0.1, 0], atol=1e-14)
                self.assertAlmostEqual(w.v[0, 2], b.v[face, 2].mean(), places=12)
                np.testing.assert_allclose(momentum(w, b), p0, atol=1e-15)
                np.testing.assert_allclose(angular(w, b), L0, atol=1e-15)

    def test_gap_and_separation_across_grid_offsets(self):
        for delta in np.arange(10) * 0.001:
            b = pad((0, 0, delta))
            b.pinned[:] = True
            w = water([[0.06, 0.06, 0.0825 + delta + DT * 0.75]])
            w.v[0, 2] = -0.5
            b.step(DT, gravity=ZERO, liquid=w)
            np.testing.assert_array_equal(b.liquid_impulses, 0)
            reaction = b.step(DT, gravity=ZERO, liquid=w)
            self.assertAlmostEqual(w.v[0, 2], -0.25, places=10)
            np.testing.assert_allclose(reaction, -b.liquid_impulses, atol=1e-14)
            self.assertAlmostEqual(reaction[:, 2].sum(), w.mass * 0.25)
            w.v[0, 2] = 0.25
            b.step(DT, gravity=ZERO, liquid=w)
            np.testing.assert_array_equal(b.liquid_impulses, 0)
            self.assertAlmostEqual(w.v[0, 2], 0.25)

    def test_sustained_contact_does_not_sink_into_support(self):
        b = pad()
        b.pinned[:] = True
        w = water((np.indices((5, 5, 2)).reshape(3, -1).T + 0.5) * 0.005 + [0.0475, 0.0475, 0.08])
        impulse = np.zeros(3)
        for _ in range(120):
            impulse += b.step(0.0002, liquid=w).sum(0)
            self.assertGreater(w.x[:, 2].min() - b.x[:, 2].max(), 0.00245)
        expected = impulse[2] - 120 * 0.0002 * 9.81 * (w.mass + b.mass.sum())
        self.assertAlmostEqual(momentum(w, b)[2], expected, places=12)

    def test_moving_support_and_unloading(self):
        b = pad()
        b.pinned[:] = True
        b.targets[:, 2] += DT * 0.3
        w = water([[0.06, 0.06, 0.0825]])
        push = b.step(DT, liquid=w, gravity=ZERO)
        self.assertAlmostEqual(w.v[0, 2], 0.3)
        np.testing.assert_allclose(momentum(w, b), push.sum(0), atol=1e-14)
        self.assertAlmostEqual(b.liquid_impulses[:, 2].sum(), -0.3 * w.mass)
        b.step(DT, gravity=ZERO)
        np.testing.assert_array_equal(b.liquid_impulses, 0)
        b.hold(1, gravity=ZERO)
        np.testing.assert_array_equal(b.liquid_impulses, 0)

    def test_off_axis_impact_with_affine_motion(self):
        b = pad(branches=[Maxwell(0.005, 3500)])
        xyz = (np.indices((3, 3, 2)).reshape(3, -1).T + 0.5) * 0.005 + [0.06, 0.05, 0.08]
        w = water(xyz, 0.002)
        w.v[:, 2] = -0.3
        w.gradient[:, 1, 0] = 0.12
        p0, L0 = momentum(w, b), angular(w, b)
        impulse = np.zeros(3)
        for _ in range(25):
            b.step(DT, liquid=w, gravity=ZERO)
            impulse += b.liquid_impulses.sum(0)
            np.testing.assert_allclose(momentum(w, b), p0, atol=1e-14)
            np.testing.assert_allclose(angular(w, b), L0, atol=1e-14)
        np.testing.assert_allclose(b.mass @ b.v, impulse, atol=1e-14)
        self.assertGreater(b.dissipated, 0)
        self.assertLess(impulse[2], -1e-4)

    def test_robot_feels_water_through_the_solid(self):
        origin = np.array([0.2, -0.1, 0.3])
        b = pad(origin)
        xyz = (np.indices((3, 3, 2)).reshape(3, -1).T + 0.5) * 0.005 + [0.0525, 0.0525, 0.05]
        w = water(xyz)
        w.v[:, 2] = 0.4
        initial = momentum(w, b)[2]
        probe = Sphere(1, tuple(origin + [0.06, 0.06, 0.09]), 0.01, 0)
        arm = slider()
        q, v = [0.0], [0.0]
        load = 0.0
        for _ in range(65):
            q, v, hits = step_elastic(
                arm, q, v, [0.0], DT, b, [probe], liquid=w, tank_origin=origin
            )
            np.testing.assert_array_equal(w.boundary_impulses, [[0, 0, 0]])
            load -= sum(hit.impulse[2] for hit in hits)
            self.assertAlmostEqual(initial, momentum(w, b)[2] + 0.1 * v[0], places=11)
        self.assertGreater(load, 1e-6)
        self.assertAlmostEqual(load, 0.1 * v[0], places=12)

    def test_inversion_rejects_the_whole_update(self):
        b = pad(branches=[Maxwell(0.005, 3500)])
        w = water([[0.06, 0.06, 0.0825]])
        w.v[0, 2] = -0.5
        b.step(DT, liquid=w, gravity=ZERO)

        def state():
            return (
                b.x,
                b.v,
                b.reaction,
                b.relaxed_strain,
                b.liquid_impulses,
                b.dissipated,
                *w._state(),
                w.boundary_impulses,
                w.body_impulses,
            )

        saved = [np.copy(a) for a in state()]
        with self.assertRaises(FloatingPointError):
            b.step(DT, liquid=w, gravity=ZERO, floor=0.1)
        with self.assertRaises(ValueError):
            b.step(DT, liquid=w, tank_origin=[0, np.nan, 0])
        for old, new in zip(saved, state(), strict=True):
            np.testing.assert_array_equal(new, old)
