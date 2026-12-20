"""Measure actual reset, trajectory and outcome diversity without rendering images."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from pathlib import Path

import numpy as np

from robophysics.diversity import TASKS, simulate


def fingerprint(sequence):
    # Ignore sub-micrometre deviations in translations and round rotation entries.
    return sha256(np.rint(np.array(sequence) * 1e6).astype("<i8").tobytes()).digest()


def collect(args):
    name, seed, mode = args
    runs = simulate(name, seed=seed, reset=mode != "dynamics", dynamics=mode != "reset")
    a, b = [run["frames"] for run in runs]
    if a[0] != b[0]:
        raise ValueError("Mismatched resets")
    motion = [f["poses"] for f in a]
    return (
        fingerprint(motion[0]),
        fingerprint(motion),
        tuple(int(x[-1]["success"]) for x in [a, b]),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--seeds", type=int, default=8)
    parser.add_argument("--mode", choices=["reset", "dynamics", "both"], default="both")
    args = parser.parse_args()
    if min(args.workers, args.seeds) < 1:
        parser.error("Expected positive worker and seed counts")
    rows = {}
    with ProcessPoolExecutor(args.workers) as pool:
        for name in TASKS:
            results = list(pool.map(collect, [(name, i, args.mode) for i in range(args.seeds)]))
            outcomes = [x[2] for x in results]
            rows[name] = {
                "unique_resets": len({x[0] for x in results}),
                "unique_default_motion": len({x[1] for x in results}),
                "default_pass": sum(a for a, b in outcomes),
                "comparison_pass": sum(b for a, b in outcomes),
                "outcome_changed": sum(a != b for a, b in outcomes),
            }
            print(name, rows[name], flush=True)
    with args.output.open("x") as out:
        json.dump(
            {"mode": args.mode, "seeds": list(range(args.seeds)), "tasks": rows}, out, indent=2
        )
        out.write("\n")


if __name__ == "__main__":
    main()
