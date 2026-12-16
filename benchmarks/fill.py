"""Time a complete feedback-controlled fill and check each lane against World."""

import argparse
import json
from time import perf_counter

import numpy as np

from robophysics.fill import dispense, make_station, scale_ml
from robophysics.world_batch import WorldBatch


def run(device, worlds):
    if worlds < 4:
        raise ValueError("Use at least four worlds")
    targets = np.array([40.0, 80.0, 120.0, 80.0])
    openings = np.array([1.0, 1.0, 1.0, 0.65])
    ids = np.arange(worlds) % 4
    batch = WorldBatch(make_station(), worlds, device=device)
    if device != "cpu":
        batch.capture()
    batch.step({"valve.0.opening": openings[ids]})
    start = perf_counter()
    result = dispense(batch, targets[ids])
    elapsed = perf_counter() - start
    host = {k: v if device == "cpu" else v.cpu().numpy() for k, v in result.items()}
    for i, target in enumerate(targets):
        world = make_station(aperture=float(openings[i]))
        world.step()
        expected = dispense(world, target)
        for key, value in expected.items():
            observed = host[key][i::4]
            np.testing.assert_allclose(
                observed, np.broadcast_to(value, observed.shape), rtol=1e-8, atol=1e-8, err_msg=key
            )
    actual = host["tank.1.volume"] * 1e6
    np.testing.assert_allclose(actual, targets[ids], atol=2.0)
    np.testing.assert_allclose(scale_ml(host), actual, atol=0.01)
    np.testing.assert_allclose(host["fixture.0.q"], 0, atol=1e-9)
    return {
        "worlds": worlds,
        "device": device,
        "duration_s": 2.8,
        "wall_s": elapsed,
        "world_steps_per_s": worlds * 1400 / elapsed,
        "targets_ml": targets.tolist(),
        "openings": openings.tolist(),
        "actual_ml": actual[:4].tolist(),
        "max_error_ml": float(np.max(abs(actual - targets[ids]))),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--worlds", type=int, default=128)
    print(json.dumps(run(**vars(parser.parse_args())), indent=2, allow_nan=False))
