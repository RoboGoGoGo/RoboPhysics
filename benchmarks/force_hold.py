"""Check an unchanged force feedback law over different pads and jaw surfaces."""

import json

import numpy as np

from robophysics.elastic import Elastic, Maxwell
from robophysics.visco_trials import PAD, ForceGrip


def trial(gain, *, n=4, refinement=1, **params):
    gripper = ForceGrip("forcehold", 100, n=n, **params)
    gripper.substeps *= refinement
    readings = []
    for _ in range(42):
        gripper.advance(gain)
        readings.append(gripper.measure())
    return {
        "gain_mm_per_Ns": gain,
        "jaw_N_at_40ms": readings[3]["grip_N"],
        "jaw_N_before_lift": readings[11]["grip_N"],
        "peak_jaw_N": max(frame["grip_N"] for frame in readings),
        "end_jaw_N": readings[-1]["grip_N"],
        "end_gap_mm": readings[-1]["gap_mm"],
        "end_clearance_mm": readings[-1]["clearance_mm"],
        "lifted": bool(min(frame["clearance_mm"] for frame in readings[-7:]) >= 35),
    }


def study():
    # All five pads have the same initial tangent and mass. Only the
    # equilibrium response or the delay before relaxation changes.
    settings = {
        "elastic": (Elastic(850, 15000, 35000), ()),
        "fast": (PAD, (Maxwell(0.015, 10000, 21000),)),
        "nominal": (PAD, (Maxwell(0.045, 10000, 21000),)),
        "slow": (PAD, (Maxwell(0.18, 10000, 21000),)),
        "soft": (Elastic(850, 3000, 8000), (Maxwell(0.045, 12000, 27000),)),
    }
    rows = []
    for key, (material, branches) in settings.items():
        for mu in (0.18, 0.38, 0.6):
            values = [trial(k, friction=mu, material=material, branches=branches) for k in (0, 16)]
            np.testing.assert_allclose(values[0]["jaw_N_at_40ms"], values[1]["jaw_N_at_40ms"])
            rows.append(
                {"material": key, "friction": mu, "fixed": values[0], "feedback": values[1]}
            )
    return {
        "cases": rows,
        "refinement": [
            {"cells_across": n, "step_divisor": r, **trial(16, n=n, refinement=r)}
            for n, r in ((2, 1), (4, 1), (4, 2), (6, 1))
        ],
    }


if __name__ == "__main__":
    print(json.dumps(study(), allow_nan=False, indent=2))
