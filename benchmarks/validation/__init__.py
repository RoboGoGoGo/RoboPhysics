"""Offline reference and regression checks for RoboPhysics."""

import hashlib
import json
import platform
import sys
from collections import Counter
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from time import perf_counter

import numpy as np

from . import dense, engines, hardware, manipulation, mechanics, mixed, reliability, systems

GROUPS = {
    "core": (
        mechanics.free_fall,
        mechanics.pendulum,
        mechanics.impact,
        mechanics.friction,
        mechanics.rolling,
        mechanics.stack,
        mechanics.grasp,
        mechanics.tumble,
        engines.joint_dynamics,
        systems.refinement,
        systems.actuator,
        systems.pressure,
        systems.circuit,
        systems.inventories,
        systems.shear_wave,
    ),
    "reliability": (reliability.rebounds, reliability.resting_stack, reliability.transmission),
    "dense": (dense.collapse, dense.hopper, dense.islands, dense.gripper_islands),
    "manipulation": (manipulation.tripod, manipulation.lift),
    "manipulation-cuda": (
        manipulation.parallel_tripod,
        manipulation.endurance,
        manipulation.parallel_lift,
    ),
    "mixed": (
        mixed.surface_impact,
        mixed.sliding_impact,
        mixed.press,
        mixed.tools,
        mixed.adaptive,
        mixed.fracture,
    ),
    "mixed-cuda": (mixed.parallel_fracture, mixed.parallel_press, mixed.parallel_fragments),
    "measurements": (systems.heater_data, systems.rubber_data, systems.column_data),
    "hardware": (hardware.pendulum, hardware.rubber_coupon),
    "mujoco": (engines.mujoco_arm, engines.mujoco_rolling),
    "pybullet": (engines.pybullet_arm, engines.pybullet_rolling),
    "cuda": (
        systems.cuda_flow,
        systems.cuda_station,
        dense.cuda_history,
        dense.cuda_grippers,
        dense.cuda_gripper_rollout,
    ),
}


class Check:
    def __init__(self, quick, data_dir):
        self.quick = quick
        self.data_dir = Path(data_dir)
        self.details = {}
        self.metrics = {}

    def error(self, key, errors, limit, *, diagnostic=False):
        """Record peak absolute error. Never treat missing or nonfinite samples as passes."""
        values = np.asarray(errors, dtype=float)
        if (
            key in self.metrics
            or not values.size
            or not np.isfinite(values).all()
            or not 0 <= limit < np.inf
        ):
            raise ValueError(f"Invalid measurement or threshold for {key}")
        peak = float(abs(values).max())
        status = "pass" if peak <= limit else ("warning" if diagnostic else "fail")
        self.metrics[key] = {
            "peak": peak,
            "limit": limit,
            "diagnostic": diagnostic,
            "status": status,
        }


def evaluate(group, case, quick=False, data_dir="build"):
    check = Check(quick, data_dir)
    start = perf_counter()
    row = {"group": group, "name": case.__name__}
    try:
        case(check)
        if not check.metrics:
            raise ValueError("Case recorded no metrics")
        json.dumps(check.details, allow_nan=False)
        row["details"] = check.details
        statuses = {m["status"] for m in check.metrics.values()}
        row["status"] = (
            "fail" if "fail" in statuses else "warning" if "warning" in statuses else "pass"
        )
    except Exception as exc:
        row.update(status="fail", error=f"{type(exc).__name__}: {exc}")
    row.update(metrics=check.metrics, elapsed_s=round(perf_counter() - start, 6))
    return row


def _provenance():
    packages = {}
    for name in ["numpy", "numba", "scipy", "mujoco", "pybullet", "pymupdf", "torch", "triton"]:
        try:
            packages[name] = version(name)
        except PackageNotFoundError:
            pass
    root = Path(__file__).resolve().parents[2]
    digest = hashlib.sha256()
    for folder in ("robophysics", "benchmarks"):
        for path in sorted((root / folder).rglob("*")):
            if path.suffix in (".py", ".urdf"):
                digest.update(path.relative_to(root).as_posix().encode())
                digest.update(hashlib.sha256(path.read_bytes()).digest())
    return {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "packages": packages,
        "source_sha256": digest.hexdigest(),
    }


def run(groups=("core",), *, quick=False, data_dir="build", strict=False, verbose=False):
    if not groups or len(set(groups)) != len(groups) or set(groups) - GROUPS.keys():
        raise ValueError("Expected distinct validation groups")
    environment = _provenance()
    rows = []
    for name in groups:
        for case in GROUPS[name]:
            row = evaluate(name, case, quick, data_dir)
            rows.append(row)
            if verbose:
                print(
                    f"{row['status']:7} {name}/{case.__name__}  {row['elapsed_s']:.3f}s",
                    file=sys.stderr,
                    flush=True,
                )
                if "error" in row:
                    print(row["error"], file=sys.stderr)
                for k, m in row["metrics"].items():
                    if m["status"] != "pass":
                        print(f"        {k}  {m['peak']:.8g} > {m['limit']:.8g}", file=sys.stderr)
    counts = Counter(row["status"] for row in rows)
    passed = not counts["fail"] and not (strict and counts["warning"])
    return {
        "format": "robophysics.validation/1",
        "quick": quick,
        "strict": strict,
        "groups": list(groups),
        "not_run": [k for k in GROUPS if k not in groups],
        "environment": environment,
        "cases": rows,
        "counts": {k: counts[k] for k in ("pass", "warning", "fail")},
        "accepted": passed,
    }
