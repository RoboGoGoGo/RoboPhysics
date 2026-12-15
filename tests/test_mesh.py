import tempfile
import unittest
from pathlib import Path

import numpy as np

from robophysics.mesh import TriangleMesh
from robophysics.rigid import Body, step_bodies
from robophysics.room import load_room
from robophysics.scene import Fixed, StaticScene


def floor(z=0.0):
    return TriangleMesh([[-1, -1, z], [1, -1, z], [1, 1, z], [-1, 1, z]], [[0, 1, 2], [3, 2, 0]])


class SurfaceTests(unittest.TestCase):
    def test_room_mesh_ranges_apply_pose_and_preserve_openings(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "native.npz"
            fields = {
                "geom_type": [7],
                "geom_bodyid": [0],
                "geom_contype": [1],
                "geom_conaffinity": [0],
                "geom_size": [[1, 1, 1]],
                "geom_names": ["slope"],
                "body_parentid": [0],
                "body_jntnum": [0],
                "geom_xpos": [[1, 0, 2]],
                "geom_xmat": [np.eye(3)],
                "geom_dataid": [0],
                "mesh_vertadr": [1],
                "mesh_vertnum": [3],
                "mesh_faceadr": [0],
                "mesh_facenum": [2],
                "mesh_vert": [[0, 0, 0], [0, 0, 0], [1, 0, 0], [0, 1, 0]],
                "mesh_face": [[0, 1, 2], [1, 1, 1]],
            }
            np.savez(path, **fields)
            room = load_room(path, origin=(1, 0, 1), yaw=np.pi / 2, triangles=True)
            self.assertEqual(room.approximated, ())
            self.assertEqual(room.discarded_faces, 1)
            d, k = room.scene.raycast([[0.1, -0.1, 2], [0.8, -0.8, 2]], [0, 0, -1])
            np.testing.assert_allclose(d, [1, np.inf])
            np.testing.assert_array_equal(k, [0, -1])
            fields["mesh_face"] = [[0, 1, 3], [0, 0, 1]]
            np.savez(path, **fields)
            with self.assertRaisesRegex(ValueError, "mesh arrays"):
                load_room(path, triangles=True)

    def test_obj_negative_indices_and_bad_input(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "shape.obj"
            p.write_text("v 0 0 0\nv 1 0 0\nv 1 1 0\nv 0 1 0\nf -4/1 -3/2 -2/3 -1/4\n")
            mesh = TriangleMesh.from_obj(p, scale=0.1)
            self.assertEqual(len(mesh.faces), 2)
            self.assertAlmostEqual(mesh.vertices.max(), 0.1)
            with self.assertRaises(ValueError):
                mesh.faces[0, 0] = 3
            for invalid in ("f 0 1 2", "f -9 -2 -1", "f 1 1 2"):
                p.write_text("v 0 0 0\nv 1 0 0\nv 1 1 0\n" + invalid)
                with self.assertRaises(ValueError):
                    TriangleMesh.from_obj(p)

    def test_two_sided_rays_mix_primitives_and_stable_ids(self):
        scene = StaticScene([floor(), Fixed([0.5, 0, 0.1], radius=0.05), floor(-0.1)])
        dist, labels = scene.raycast(
            [[0, 0, 1], [0.5, 0, 1], [0, 0, -1], [2, 0, 1]],
            [[0, 0, -1], [0, 0, -1], [0, 0, 1], [0, 0, -1]],
        )
        np.testing.assert_allclose(dist, [1, 0.85, 0.9, np.inf])
        np.testing.assert_array_equal(labels, [0, 1, 2, -1])
        self.assertEqual(scene.query([-0.1] * 3, [0.1] * 3), [0, 2])
        self.assertEqual(scene.raycast([0, 0, 0.2], [0, 0, -1], near=0.21)[1], 2)

    def test_sweep_face_seam_edge_vertex_and_miss(self):
        scene = StaticScene([floor()])
        for x, y in [(0, 0), (1.06, 0), (1.06, 1.04)]:
            t, i, n = scene.sweep_sphere([x, y, 0.5], 0.1, [0, 0, -2])
            self.assertEqual(i, 0)
            h = np.sqrt(0.01 - max(0, x - 1) ** 2 - max(0, y - 1) ** 2)
            self.assertAlmostEqual(t, (0.5 - h) / 2)
            self.assertAlmostEqual(n[2], h / 0.1)
        self.assertIsNone(scene.sweep_sphere([1.09, 1.09, 0.5], 0.1, [0, 0, -2]))
        self.assertIsNone(scene.sweep_sphere([0, 0, 0.5], 0.1, [0, 0, 0]))

    def test_fast_thin_surface_and_resting_load(self):
        scene = StaticScene([floor()])
        for geometry in ({"radius": 0.01}, {"half_extents": [0.02, 0.03, 0.01]}):
            for side in (-1, 1):
                b = Body(0.1, [0, 0, 0.05 * side], **geometry)
                b.velocity[2] = -side * 100
                for _ in range(35):
                    hits = step_bodies([b], 0.001, scene=scene, gravity=[0, 0, -side * 9.81])
                    self.assertGreaterEqual(side * b.position[2], 0.01 - 1e-6)
                self.assertAlmostEqual(
                    sum(h.impulse[2] for h in hits) * 1000, side * 0.981, places=4
                )
                self.assertLess(np.linalg.norm(b.velocity), 1e-5)
                if b.radius:
                    self.assertEqual(len(hits), 1)
