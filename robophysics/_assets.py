"""Packaged RoboAssets laboratory models. No network or optional imports at reset."""

import json
from copy import deepcopy
from functools import lru_cache
from importlib.resources import files

import numpy as np


@lru_cache(maxsize=1)
def _library():
    data = json.loads(files("robophysics").joinpath("instruments.json").read_bytes())
    if data["format"] != "roboassets.instruments/1":
        raise ValueError("Unsupported RoboAssets laboratory models")
    return data


def world_model(name):
    return deepcopy(_library()["models"][name]["model"])


@lru_cache(maxsize=None)
def _mesh(key):
    mesh = _library()["meshes"][key]
    xyz = np.asarray(mesh["xyz"], dtype=float)
    faces = np.asarray(mesh["faces"], dtype=np.int64)
    xyz.flags.writeable = faces.flags.writeable = False
    return xyz, faces


def bind_parts(name, parts):
    """Attach local asset meshes to the solver's moving links in sensor ID order."""
    spec = _library()["models"][name]["parts"]
    for part, asset in zip(parts, spec, strict=True):
        surface = ("particles" if part.radius else "dynamic") if part.dynamic else None
        if asset["name"] != part.name or asset.get("surface") != surface:
            raise ValueError(f"RoboAssets link mismatch in {name}: {part.name}")
        part.color = asset["color"]
        if surface is None:
            xyz, faces = _mesh(asset["mesh"])
            part.xyz, part.faces = xyz.copy(), faces.copy()
