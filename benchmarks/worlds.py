"""Time independent functional worlds, including observation and control transfer."""

import argparse
import json
from statistics import median
from time import perf_counter

import numpy as np

from robophysics.functional_examples import make_dispenser
from robophysics.world import World
from robophysics.world_batch import WorldBatch


def benchmark(device, worlds, steps, repeats):
    if worlds < 4 or steps < 100 or repeats < 1:
        raise ValueError("Use at least four worlds, 100 steps and one repeat")
    w = World(make_dispenser(), dt=0.002)
    batch = WorldBatch(w, worlds, device=device)
    hardware = "CPU"

    def sync():
        if device != "cpu":
            torch.cuda.synchronize(batch.device)

    if device != "cpu":
        import torch

        hardware = torch.cuda.get_device_name(batch.device)
        batch.capture()
    ids = np.arange(worlds)
    controls = {
        "fixture.0.effort": np.where(ids % 4 == 0, 0.1, 1.0),
        "valve.0.opening": np.where(ids % 4 == 1, 0.0, np.where(ids % 4 == 2, 0.5, 1.0)),
    }
    times = []
    sample = None
    for trial in range(repeats + 1):
        batch.reset()
        sync()
        start = perf_counter()
        state = batch.step(controls, steps=steps)
        sync()
        if trial:
            times.append(perf_counter() - start)
        now = {k: v[:4].tolist() for k, v in state.items()}
        if sample is not None and now != sample:
            raise AssertionError("Replay changed across trials")
        sample = now
    for i in range(4):
        w.reset()
        reference = w.step({k: v[i] for k, v in controls.items()}, steps=steps)
        for k, v in reference.items():
            np.testing.assert_allclose(sample[k][i], v, atol=1e-9, rtol=1e-9, err_msg=k)
    # Four independent input classes repeat throughout the batch.
    # Check every lane after timing, including outputs from switches and pumps.
    for k, values in state.items():
        actual = values if device == "cpu" else values.cpu().numpy()
        np.testing.assert_array_equal(actual, np.asarray(sample[k])[ids % 4], err_msg=k)
    volumes = np.array(sample["tank.1.volume"]) * 1e6
    if not (volumes[0] == volumes[1] == 0 and 0 < volumes[2] <= volumes[3]):
        raise AssertionError("Unresponsive controls or lane interference")
    return {
        "device": device,
        "hardware": hardware,
        "worlds": worlds,
        "steps": steps,
        "model": w.model_id,
        "sample_ml": volumes.tolist(),
        "seconds": times,
        "median_world_steps_s": worlds * steps / median(times),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--worlds", type=int, default=4096)
    parser.add_argument("--steps", type=int, default=500)
    parser.add_argument("--repeats", type=int, default=5)
    print(json.dumps(benchmark(**vars(parser.parse_args())), indent=2, allow_nan=False))
