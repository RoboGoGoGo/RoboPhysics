"""Compare one and two thermal probes with unknown sample temperature."""

import json

import numpy as np

from robophysics.conduction import Layer, Slab
from robophysics.sensors import thermal_fraction

# Conductivity, volumetric heat capacity and (for probes) readout depth.
SAMPLES = [(0.16, 1e6), (1.0, 1.44e6), (4.0, 2.56e6)]
PROBES = [(0.4, 1.6e6, 0.00015), (0.72, 2e6, 0.00025)]
START = (310.0, 298.0)
TIMES = np.array([0.1, 0.5])


def response(probe, effusivity, resistance):
    """Expected temperature drop per kelvin of initial difference, by material, R and time."""
    from scipy.special import erfc, erfcx

    k, c, depth = probe
    sensor = np.sqrt(k * c)
    b = (effusivity / (effusivity + sensor))[:, None, None]
    z = depth / (2 * np.sqrt((k / c) * TIMES))
    tau = resistance[None, :, None] * sensor * b
    shift = np.full((*tau.shape[:2], len(TIMES)), np.inf)
    np.divide(np.sqrt(TIMES), tau, where=tau > 0, out=shift)
    return b * (erfc(z) - np.exp(-z * z) * erfcx(z + shift))


def match(template, pair):
    """Fit one resistance shared by the tips. The object temperature cancels."""
    contrast = START[0] - START[1]
    drop = contrast - (pair[..., 0] - pair[..., 1])
    error = drop[:, None, None, :] - contrast * template
    return np.sum(error**2, axis=-1).min(axis=2).argmin(axis=1)


def touch(sample, temperature, probe, start, resistance=0.0, refine=1):
    k, c, depth = probe
    stack = Slab(
        [Layer(0.01, 100 * refine, *sample, temperature), Layer(0.005, 50 * refine, k, c, start)],
        area=1e-4,
        resistance=resistance,
    )
    readings = []
    for step in range(1, 250 * refine + 1):
        stack.step(0.002 / refine)
        if step in (50 * refine, 250 * refine):
            readings.append(np.interp(0.01 + depth, stack.x, stack.temperature))
    return np.array(readings)


def sweep(refine=2):
    effusivity = np.sqrt(np.prod(SAMPLES, axis=1))
    for r in [
        (0, 0),
        (1e-4, 1e-4),
        (5e-4, 5e-4),
        (4e-4, 6e-4),
        (6e-4, 4e-4),
        (1e-4, 9e-4),
        (9e-4, 1e-4),
    ]:
        # Reuse exactly the same sensor noise for the different interfaces.
        rng = np.random.default_rng(517)
        for k, c, depth in PROBES:
            probe = (k, c, depth)
            targets = effusivity / (effusivity + np.sqrt(k * c))
            template = response(probe, effusivity, np.arange(0, 8.1e-4, 1.3e-5))
            ideal = fitted = 0
            hits = np.zeros((2, 2), int)
            count = 0
            for label, sample in enumerate(SAMPLES):
                for initial in range(284, 309, 4):
                    pair = np.stack(
                        [
                            touch(sample, initial, probe, p, R, refine)
                            for p, R in zip(START, r, strict=True)
                        ],
                        axis=1,
                    )
                    draws = pair + rng.normal(0, 0.05, (128, 2, 2))
                    for i, time in enumerate(TIMES):
                        read = draws[:, i]
                        # The one-probe observer assumes a passive sample at 296 K.
                        # Give both observers the same noisy warm reading.
                        single = np.column_stack([read[:, 0], np.full(len(read), 296.0)])
                        for j, (start, values) in enumerate([((310, 296), single), (START, read)]):
                            b = thermal_fraction(
                                start, values, time, depth=depth, diffusivity=k / c
                            )
                            prediction = abs(b[:, None] - targets).argmin(1)
                            hits[i, j] += np.count_nonzero(prediction == label)
                    ideal += np.count_nonzero(match(template[:, :1], draws) == label)
                    fitted += np.count_nonzero(match(template, draws) == label)
                    count += len(draws)
            yield {
                "resistance": r,
                "depth_mm": depth * 1000,
                "n": count,
                "one_100ms": int(hits[0, 0]),
                "two_100ms": int(hits[0, 1]),
                "one_500ms": int(hits[1, 0]),
                "two_500ms": int(hits[1, 1]),
                "two_times_perfect": ideal,
                "two_times_fit": fitted,
            }


if __name__ == "__main__":
    for row in sweep():
        print(json.dumps(row), flush=True)
