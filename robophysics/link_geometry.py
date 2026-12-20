"""Compound convex link geometry with URDF-local poses."""

from dataclasses import dataclass, field

import numpy as np

from .mesh import TriangleMesh
from .scene import Fixed
from .solid import Solid


@dataclass(frozen=True)
class LinkMesh:
    """Collision mesh at a local origin. Link mass comes from the robot model."""

    body: int
    mesh: TriangleMesh
    origin: tuple = (0, 0, 0)
    orientation: tuple = ((1, 0, 0), (0, 1, 0), (0, 0, 1))
    friction: float = 0.5
    compliant: bool = False
    floor_contact: bool = True
    solid: Solid = field(init=False, repr=False, compare=False)
    radius = None

    def __post_init__(self):
        if not isinstance(self.body, (int, np.integer)) or self.body < 0:
            raise ValueError("Invalid link index")
        transform = Fixed(
            self.origin, radius=1.0, rotation=self.orientation, friction=self.friction
        )
        solid = Solid(self.mesh)
        object.__setattr__(self, "solid", solid)
        object.__setattr__(self, "origin", tuple(transform.position))
        object.__setattr__(self, "orientation", tuple(map(tuple, transform.rotation)))
        object.__setattr__(
            self, "center", tuple(transform.position + transform.rotation @ solid.center)
        )
        object.__setattr__(self, "rotation", tuple(map(tuple, transform.rotation @ solid.axes)))
        object.__setattr__(self, "half", tuple(np.abs(solid.vertices).max(0)))

    def posed(self, position, rotation):
        return _Placed(
            position + rotation @ self.center,
            rotation @ self.rotation,
            np.array(self.half),
            self.friction,
            self.solid,
            (rotation @ np.asarray(self.orientation)[:, 2], self.length / 2, self.cap_radius)
            if isinstance(self, LinkCapsule)
            else None,
        )


@dataclass(frozen=True)
class _Placed:
    position: np.ndarray
    rotation: np.ndarray
    half: np.ndarray
    friction: float
    solid: Solid
    capsule: tuple | None
    radius = None


def round_link(radius, length, *, capsule=True, sides=16):
    """Inscribed cylinder or capsule along local Z. Length excludes both caps."""
    if not (
        0 < radius < np.inf
        and 0 < length < np.inf
        and type(sides) is int
        and sides >= 8
        and sides % 4 == 0
    ):
        raise ValueError("Expected positive dimensions and a multiple of four sides >= 8")
    rings = []
    angles = np.arange(sides) * 2 * np.pi / sides
    for end in (-1, 1):
        phi = np.arange(sides // 4) * 2 * np.pi / sides if capsule else [0.0]
        for a in phi[::-1] if end < 0 else phi:
            r = radius * np.cos(a)
            z = end * (length / 2 + radius * np.sin(a))
            rings.extend(
                zip(r * np.cos(angles), r * np.sin(angles), np.full(sides, z), strict=True)
            )
    n = len(rings)
    tip = length / 2 + (radius if capsule else 0.0)
    rings.extend([(0, 0, -tip), (0, 0, tip)])
    faces = []
    for k in range(n):
        j = k + 1 if (k + 1) % sides else k + 1 - sides
        if k < sides:
            faces.append((n, j, k))
        if k >= n - sides:
            faces.append((n + 1, k, j))
        else:
            faces.extend([(k, j, j + sides), (k, j + sides, k + sides)])
    return TriangleMesh(rings, faces)


@dataclass(frozen=True, kw_only=True)
class LinkCapsule(LinkMesh):
    """Link-local Z segment with hemispherical caps. Length excludes the caps."""

    mesh: TriangleMesh = field(init=False, repr=False, compare=False)
    cap_radius: float
    length: float
    sides: int = 16

    def __post_init__(self):
        object.__setattr__(self, "mesh", round_link(self.cap_radius, self.length, sides=self.sides))
        super().__post_init__()
        # Analytic segment is centered exactly at the authoring origin.
        object.__setattr__(self, "center", self.origin)
