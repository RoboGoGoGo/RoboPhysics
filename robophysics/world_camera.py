"""Calibrated colors, depth and instance IDs from physical scene geometry."""

import numpy as np

from ._geometry import _Geometry
from .arm import dynamics
from .camera import Pinhole
from .mesh import TriangleMesh
from .world import World
from .world_batch import WorldBatch

_PALETTE = (
    (66, 164, 200),
    (242, 164, 57),
    (46, 179, 139),
    (208, 95, 81),
    (135, 113, 202),
    (216, 220, 230),
)


class WorldCamera:
    """Render CPU frames for a World or one explicit WorldBatch lane.

    Draw rigid geometry, deformed surfaces and particle markers. IDs are stable
    across steps, resets and matching models. Background ID and depth are zero.
    """

    def __init__(self, env, camera, *, colors=None, samples=1):
        if not isinstance(env, (World, WorldBatch)) or not isinstance(camera, Pinhole):
            raise ValueError("Expected a world and calibrated Pinhole")
        if type(samples) is not int or samples not in (1, 3):
            raise ValueError("Expected 1 or 3 samples per axis")
        self.env = env
        self.camera = camera
        self.samples = samples
        self._batch = isinstance(env, WorldBatch)
        self._model = model = env._world if self._batch else env
        self._ids = {}
        self._aliases = model.aliases
        paint = {}
        for name, value in (colors or {}).items():
            name = self._aliases.get(name, name)
            rgb = np.asarray(value)
            if (
                name in paint
                or rgb.shape != (3,)
                or rgb.dtype.kind not in "iu"
                or (rgb < 0).any()
                or (rgb > 255).any()
            ):
                raise ValueError("Expected unique colors with three byte components")
            paint[name] = rgb

        def assign(name):
            number = len(self._ids) + 1
            if number > 65535:
                raise ValueError("Too many camera instances")
            self._ids[name] = number
            return number, paint.pop(name, _PALETTE[(number - 1) % len(_PALETTE)])

        geo = _Geometry()

        def fixed(part, index, color):
            if isinstance(part, TriangleMesh):
                geo.add(index, part.vertices, part.faces, color)
            elif part.radius is not None:
                geo.sphere(index, part.position, part.radius, color)
            else:
                geo.box(index, part.position, part.half, color, part.rotation)

        self._moving = []
        for fixture in model._machine.fixtures:
            name = model._names[fixture]
            index, color = assign(name)
            self._moving.append((index, fixture, name))
            for part in fixture.parts:
                fixed(part, index, color)
        for body in model._bodies:
            name = model._names[body]
            index, color = assign(name)
            self._moving.append((index, None, name))
            if body.solid is not None:
                geo.add(index, body.solid.vertices, body.solid.faces, color)
            elif body.radius is not None:
                geo.sphere(index, np.zeros(3), body.radius, color)
            else:
                geo.box(index, np.zeros(3), body.half, color)
        self._nodes = []
        if model._network is not None:
            spec = model._network.spec
            for i in range(len(spec.points)):
                index, color = assign(f"node.{i}")
                self._nodes.append(index)
                geo.sphere(index, np.zeros(3), spec.radius, color)
        self._links = []
        for i, probe in enumerate(model._spheres):
            index, color = assign(f"probe.{i}")
            self._links.append((index, int(probe.body)))
            if hasattr(probe, "solid"):
                geo.add(
                    index,
                    probe.center + probe.solid.vertices @ np.asarray(probe.rotation).T,
                    probe.solid.faces,
                    color,
                )
            elif probe.radius is None:
                geo.box(index, probe.center, probe.half, color, np.asarray(probe.rotation))
            else:
                geo.sphere(index, probe.center, probe.radius, color)
        for i, (link, mesh) in enumerate(model._surface_tools):
            index, color = assign(f"tool.{i}")
            self._links.append((index, int(link)))
            geo.add(index, mesh.vertices, mesh.faces, color)
        scene = model._options.get("scene")
        if scene is not None:
            for i, part in enumerate(scene.shapes):
                fixed(part, *assign(f"fixed.{i}"))
        self._meshes = []
        self._particles = None
        continuum = model._continuum
        if continuum is not None:
            for name, surface in continuum.surfaces.items():
                index, color = assign(f"material.{name}")
                mesh = surface.model
                # Keep both sides of potential cracks in the render mesh.
                # Intact internal faces remain hidden by the outer boundary.
                faces = mesh.faces if hasattr(mesh, "faces") else mesh._boundary[0]
                self._meshes.append((slice(geo.count, geo.count + len(mesh.x)), mesh))
                geo.add(index, mesh.x, faces, color)
            water = continuum.liquid
            if water is not None:
                # One octahedron per particle, all sharing a single instance ID.
                index, color = assign("liquid")
                radius = 0.5 * np.cbrt(water.volume)
                offsets = radius * np.vstack((np.eye(3), -np.eye(3)))
                faces = np.array([[i, j, k] for i in (0, 3) for j in (1, 4) for k in (2, 5)])
                indices = faces[None] + 6 * np.arange(len(water.x))[:, None, None]
                self._particles = slice(geo.count, geo.count + 6 * len(water.x))
                geo.add(index, np.tile(offsets, (len(water.x), 1)), indices.reshape(-1, 3), color)
        if paint or not self._ids:
            raise ValueError("Unknown color target or no renderable geometry")
        self._vertices, self._frames, self._faces, self._colors, self._labels = geo.pack()

    @property
    def instances(self):
        return self._ids.copy()

    def instance_id(self, name):
        return self._ids[self._aliases.get(name, name)]

    def _poses(self, lane):
        """Read the rigid transforms shared by the camera and the interactive viewer."""
        if self._batch:
            if type(lane) is not int or not 0 <= lane < self.env.size:
                raise ValueError("Select one valid batch lane")

            def read(key):
                # Transfer only the selected lane's poses from the physics device.
                value = self.env._state[self.env._keys[key]][lane]
                return value.cpu().numpy() if hasattr(value, "cpu") else value
        else:
            if lane is not None:
                raise ValueError("Lane selection requires a batch")
            read = self.env.observe().__getitem__
        count = len(self._ids) + 1
        offsets = np.zeros((count, 3))
        rotations = np.tile(np.eye(3), (count, 1, 1))
        for index, fixture, name in self._moving:
            if fixture is None:
                offsets[index] = read(name + ".position")
                rotations[index] = read(name + ".rotation")
            else:
                offsets[index], rotations[index] = fixture.transform(read(name + ".q"))
        if self._nodes:
            offsets[self._nodes] = read("material.position")
        if self._links:
            arm = self._model._arm
            if self._model._free_root:
                from .mechanisms import mounted_arm

                arm = mounted_arm(arm, read("arm.base_rotation"))
            _, _, origins, frames = dynamics(arm, read("arm.q"), read("arm.v"))
            for index, body in self._links:
                offsets[index] = origins[body]
                rotations[index] = frames[body]
        return offsets, rotations

    def render(self, *, lane=None):
        """Return a Frame with RGB bytes, axial depth in metres and uint16 IDs."""
        offsets, rotations = self._poses(lane)
        p = offsets[self._frames] + np.einsum("nij,nj->ni", rotations[self._frames], self._vertices)
        for vertices, mesh in self._meshes:
            p[vertices] = mesh.x
        if self._particles is not None:
            continuum = self._model._continuum
            p[self._particles].reshape(-1, 6, 3)[:] += (continuum.liquid.x + continuum.origin)[
                :, None, :
            ]
        return self.camera.render(p, self._faces, self._colors, self._labels, samples=self.samples)
