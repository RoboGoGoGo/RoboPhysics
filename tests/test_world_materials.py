"""Cross-solver regression checks for scalar World."""

import json
import unittest
from unittest.mock import patch

import numpy as np
from test_contact import sheet, slider
from test_elastic_contact import block
from test_liquid import block as pool
from test_wet_elastic import pad, water
from test_wet_sheet import panel

from robophysics.actuation import JointMotor
from robophysics.camera import Pinhole
from robophysics.contact import LinkBox, Sphere, Stitch, step_materials
from robophysics.elastic import Maxwell
from robophysics.functional_examples import make_dispenser
from robophysics.liquid import Liquid
from robophysics.rigid import Body, step_bodies
from robophysics.world import World
from robophysics.world_batch import WorldBatch
from robophysics.world_camera import WorldCamera

DT = 1e-4
ZERO = (0, 0, 0)


class MaterialWorldTests(unittest.TestCase):
    def test_motor_drives_stitched_pad_like_material_solver(self):
        skin, solid = sheet(), block()
        skin.x[:, 2] = 0.04
        solid.pinned[:] = solid.x[:, 2] == 0
        i = np.argmax(solid.x[:, 2])
        skin.x += solid.x[i] - skin.x[0]
        models = {"cover": skin, "pad": solid}
        seam = Stitch("cover", 0, "pad", int(i))
        probes = [Sphere(1, (*skin.x.mean(0)[:2], 0.0), 0.005)]
        q, v = np.array([0.0455]), np.array([-0.2])
        w = World(
            arm=slider(),
            q=q,
            v=v,
            dt=DT,
            spheres=probes,
            materials=models,
            stitches=[seam],
            motor=JointMotor(),
            effort_limits=[4],
            iterations=12,
        )
        for _ in range(3):
            state = w.step({"arm.command": [-1.0]})
            q, v, hits = step_materials(
                slider(), q, v, [-1.0], DT, models, probes, stitches=[seam], iterations=12
            )
            np.testing.assert_allclose(state["arm.v"], v, atol=1e-12)
            np.testing.assert_allclose(
                state["material.stitch_impulses"], hits.stitch_impulses, atol=1e-13
            )
            for name, model in models.items():
                np.testing.assert_allclose(state[f"material.{name}.position"], model.x, atol=1e-13)
                reaction = -sum((h.impulse for h in hits[name]), np.zeros(3))
                np.testing.assert_allclose(
                    state[f"material.{name}.probe_impulses"][0], reaction, atol=1e-12
                )
        self.assertGreater(state["material.cover.probe_impulses"][0, 2], 0)
        self.assertGreater(np.linalg.norm(state["material.stitch_impulses"]), 0)

    def test_robot_drives_ball_against_sheet_in_same_step(self):
        # The two dry contacts must share a velocity even though the ball starts at rest.
        for dt in (DT, DT / 2):
            s = sheet()
            ball = Body(0.03, [0, 0, 0.0055], radius=0.005)
            w = World(
                dt=dt,
                arm=slider(),
                q=[0.0155],
                v=[-0.2],
                bodies=[ball],
                spheres=[Sphere(1, ZERO, 0.005)],
                materials={"film": s},
                iterations=60,
            )
            out = w.step()
            self.assertTrue(w.contacts)
            vb = out["body.0.velocity"][2]
            vs = out["material.film.velocity"][:, 2]
            self.assertLess(vb, 0)
            np.testing.assert_allclose(vs, vb, atol=1e-10)
            self.assertAlmostEqual(vb, out["arm.v"][0], places=10)
            self.assertAlmostEqual(0.13 * vb + s.mass @ vs, -0.02, places=12)
            self.assertAlmostEqual(out["material.film.body_impulses"][0, 2], -s.mass @ vs)
            np.testing.assert_array_equal(ball.velocity, 0)

    def test_ball_sliding_on_pad_transmits_spin_and_linear_impulse(self):
        b = block()
        faces = b.surface[0]
        ids = faces[np.flatnonzero((b.x[faces, 2] == 0.04).all(1))[0]]
        ball = Body(0.1, b.x[ids].mean(0) + [0, 0, 0.005], radius=0.005, friction=0.4)
        ball.velocity[:] = (0.15, 0.0, -0.2)
        w = World(dt=DT, bodies=[ball], gravity=ZERO, materials={"pad": b})
        out = w.step()
        impulse = out["material.pad.body_impulses"][0]
        self.assertGreater(impulse[2], 0)
        self.assertLess(impulse[0], 0)
        np.testing.assert_allclose(
            out["body.0.angular_momentum"], np.cross([0, 0, -0.005], impulse), atol=1e-14
        )
        np.testing.assert_allclose(b.mass @ out["material.pad.velocity"], -impulse, atol=1e-13)
        np.testing.assert_allclose(
            ball.mass * (out["body.0.velocity"] - ball.velocity), impulse, atol=1e-14
        )

    def test_single_grid_and_momentum(self):
        s, b = panel([0, 0, -0.014]), pad()
        liquid = water([[0.045, 0.045, 0.037], [0.06, 0.06, 0.0825], [0.11, 0.11, 0.05]])
        liquid.v[:, 2] = [0.25, -0.35, 0.1]
        sphere = Body(0.01, [0.11, 0.11, 0.064], radius=0.015)
        world = World(
            dt=DT,
            arm=slider(),
            materials={"film": s, "pad": b},
            liquid=liquid,
            bodies=[sphere],
            spheres=[Sphere(1, (0.12, 0.12, 0.12), 0.004)],
        )
        with patch.object(Liquid, "_advance", autospec=True, side_effect=Liquid._advance) as step:
            out = world.step()
            self.assertEqual(step.call_count, 1)
        self.assertGreater(out["material.film.liquid_impulses"][:, 2].sum(), 0)
        self.assertLess(out["material.pad.liquid_impulses"][:, 2].sum(), 0)
        self.assertGreater(out["liquid.body_impulses"][0, 2], 0)
        momentum = (
            liquid.mass * out["liquid.velocity"].mean(0)
            + s.mass @ out["material.film.velocity"]
            + b.mass @ out["material.pad.velocity"]
            + sphere.mass * out["body.0.velocity"]
        )
        np.testing.assert_allclose(momentum, liquid.mass * liquid.v.mean(0), atol=1e-13)

    def test_offset_tank_and_rigid_body_match_standalone(self):
        origin = np.array([0.2, -0.1, 0.34])
        w = pool()
        b = Body(0.004, origin + [0.02, 0.045, 0.045], radius=0.025)
        b.velocity[0] = 0.2
        world = World(dt=DT, liquid=w, tank_origin=origin, bodies=[b], gravity=ZERO)
        out = world.step(steps=3)
        for _ in range(3):
            step_bodies([b], DT, liquid=w, tank_origin=origin, gravity=ZERO)
        np.testing.assert_array_equal(out["liquid.position"], w.x)
        np.testing.assert_array_equal(out["liquid.body_impulses"], w.body_impulses)
        np.testing.assert_array_equal(out["body.0.velocity"], b.velocity)

    def test_portable_history_persistent_controls_and_atomic_rollback(self):
        def create():
            b = pad(branches=(Maxwell(0.004, 3600, 8200),))
            b.pinned[:] = b.x[:, 2] == 0.06
            s = panel([0, 0, -0.014])
            s.warm_start = 0.5
            return World(
                make_dispenser(),
                dt=DT,
                materials={"pad": b, "cloth": s},
                liquid=water([[0.06, 0.06, 0.0825]], tau=0.002),
                gravity=ZERO,
            )

        a, b = create(), create()
        start = a.state_dict()
        targets = a.observe()["material.pad.targets"]
        targets[:, 2] += 1e-6
        out = a.step(
            {
                "material.pad.targets": targets,
                "fixture.0.effort": 0.1,
                "material.cloth.force": np.full((4, 3), 0.001),
            },
            steps=4,
        )
        self.assertGreater(out["material.pad.dissipated"], 0)
        self.assertNotEqual(out["fixture.0.q"], 0)
        out["material.pad.position"][:] = np.nan
        saved = json.loads(json.dumps(a.state_dict(), allow_nan=False))
        b.restore(saved)
        advance = Liquid._advance
        calls = []

        def reject(w, *args, **kwargs):
            calls.append(1)
            if len(calls) == 2:
                raise FloatingPointError("rejected grid")
            return advance(w, *args, **kwargs)

        with patch.object(Liquid, "_advance", reject), self.assertRaises(FloatingPointError):
            a.step({"fixture.0.effort": 0}, steps=3)
        self.assertEqual(len(calls), 2)
        self.assertEqual(a.state_dict(), saved)
        a.step(steps=3)
        b.step(steps=3)
        self.assertEqual(a.state_dict(), b.state_dict())
        a.reset()
        self.assertEqual(a.state_dict(), start)

    def test_camera_tracks_deformation_and_local_tank_after_restore(self):
        solid = block()
        solid.pinned[:] = True
        w = World(
            dt=DT,
            materials={"pad": solid},
            gravity=ZERO,
            liquid=water([[0.04, 0.04, 0.04]]),
            tank_origin=(0.01, -0.04, -0.04),
        )
        lens = Pinhole(121, 121, [0, 0, 0.15], [0, 0, 0], up=[0, 1, 0], fovy=60)
        camera = WorldCamera(w, lens)
        initial = camera.render()
        self.assertEqual(initial.instance[60, 60], camera.instance_id("material.pad"))
        self.assertTrue(np.any(initial.instance == camera.instance_id("liquid")))
        self.assertAlmostEqual(initial.depth[60, 60], 0.11, places=6)
        targets = solid.targets.copy()
        targets[targets[:, 2] == 0.04, 2] += 0.0001
        w.step({"material.pad.targets": targets})
        self.assertAlmostEqual(camera.render().depth[60, 60], 0.1099, places=6)
        w.reset()
        np.testing.assert_array_equal(camera.render().depth, initial.depth)

    def test_invalid_geometry_state_and_bindings(self):
        w = World(dt=DT, liquid=pool(), materials={"pad": block()})
        start = w.state_dict()
        for key, value in (
            ("liquid.position", -1),
            ("liquid.ratio", 0),
            ("material.pad.position", 0),
            ("material.pad.dissipated", -1),
        ):
            bad = w.state_dict()
            bad["state"][key] = np.full_like(w.observe()[key], value).tolist()
            with self.assertRaises(ValueError):
                w.restore(bad)
            self.assertEqual(w.state_dict(), start)
        with self.assertRaises(ValueError):
            w.step({"liquid.position": w.observe()["liquid.position"]})
        with self.assertRaises(ValueError):
            WorldBatch(w, 2)
        b = block()
        for opts in [
            {"materials": {"a": b, "b": b}},
            {"materials": {"bad.name": b}},
            {"stitches": [Stitch("a", 0, "b", 0)]},
            {"tank_origin": ZERO},
            {"arm": slider(), "spheres": [LinkBox(1, ZERO, (0.1,) * 3)], "liquid": pool()},
        ]:
            with self.assertRaises(ValueError):
                World(dt=DT, **opts)
        with self.assertRaises(ValueError):
            World(dt=2 * b.max_dt, materials={"a": b})
        with self.assertRaises(ValueError):
            World(dt=0.1, liquid=pool())
        with self.assertRaises(ValueError):
            World(dt=DT, materials={"pad": b}, liquid=pool(), tank_origin=[1, 0, 0]).restore(start)
