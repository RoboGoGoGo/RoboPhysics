# Calibrating and varying episode physics

Use synchronized, fixed-rate records. Keep a separate motion or object
out of the fit for evaluation. The routines below do not supply measured
parameters for a particular robot.

## Fit passive joint loads

```python
import numpy as np
from robophysics.calibration import fit_passive
from robophysics.urdf import load_urdf
from robophysics.world import World

robot = load_urdf("arm.urdf", exact_boxes=True)
with np.load("unloaded.npz", allow_pickle=False) as log:
    result = fit_passive(robot, log["q"], log["v"], log["effort"],
                         float(log["dt"]), mask=log["free"])
print(result.samples, result.rms_effort)
world = World(dt=0.001, **result.robot.world_options())
```

For N intervals use N+1 rows of joint position and velocity and N rows
of applied effort, all in URDF joint order. Record angles in unwrapped
radians, displacements in metres and effort in N or N m. Use the
measured output at the joint. The commanded effort can differ because
of motor losses, latency and saturation. Supply a boolean `free` vector
to retain intervals without external loads. Use a known sample interval
in seconds and sufficiently smooth velocities for finite differences.

The fit removes modeled inertia, velocity-dependent terms and gravity
from measured effort. It solves a nonnegative least-squares problem for
viscous damping and sliding friction per joint. The fit excludes stop
and speed-limit samples, near-zero velocities and velocity reversals.
It rejects poorly excited joints and coupled models. RMS errors describe
the fitted samples. Wrong mass properties, unknown payloads, sensor delay
and external contact will bias the inferred coefficients.

## Fit local compression

`fit_surface(compression, rate, force, friction=...)` returns a
`Surface` and RMS force residual. Use loaded samples from one patch,
with positive compression in m, signed compression rate in m/s and
nonnegative normal force in N. Vary the loading rate and indentation
independently. Supply friction from a separate slide measurement.
This linear spring and damper model cannot capture plastic deformation.

## Vary an episode

```python
from robophysics.calibration import Variation
from robophysics.rigid import Body
from robophysics.surfaces import Surface
from robophysics.urdf import load_urdf
from robophysics.world import World

robot = load_urdf("benchmarks/validation/two_link.urdf")
box = Body(0.15, [0, 0, 0.02], half_extents=[0.04, 0.03, 0.02])
variation = Variation(mass=0.1, friction=0.15, damping=0.05, stiffness=0.1)
options = variation.sample(robot, seed=42, bodies=[box],
                           surfaces={"body.0": Surface(0.6, 20000, 10)})
world = World(dt=0.001, floor=0, **options)
```

The widths here are illustrative. Each draw is uniform around the nominal
value. A link or payload uses the same density factor for mass and inertia.
Probes from the same named geometry share a friction draw. Zero nominal
values stay zero. Save the seed, widths, input models, engine revision
and model ID with each episode. A batch shares one physical model across
its lanes. Construct separate batches for distinct parameter draws.

## Measured revolute joint

Run `python -m benchmarks.measured_hinge` from the repository. It caches three
[DFKI pendulum logs](https://github.com/dfki-ric-underactuated-lab/torque_limited_simple_pendulum/tree/dbd72be94453939a75e0833ab0da00816daa1329/results)
in build/ and checks their SHA-256 digests. Only data_measured.csv is used.
The iLQR record fits inertia, peak gravitational torque, viscous and dry
friction with `fit_hinge(time, angle, speed, torque, window=20)`. Integrating
the torque equation avoids differentiating quantized speeds. The fit uses
overlapping windows without reversals and estimates 0.16361 kg m²,
3.24449 Nm, 0.02761 Nm s/rad and 0.07340 Nm respectively.

The two other controllers provide separate evaluation records. Start each
nonoverlapping window at the measured state, integrate the rigid solver with
trapezoid-averaged measured torque at the logged timestamps, then score the
first endpoint at or beyond the horizon. No feedback within a window.

| Log | Horizon | Windows | Angle RMS (rad) | Speed RMS (rad/s) |
|---|---:|---:|---:|---:|
| Direct collocation | 50 ms | 68 | 0.00708 | 0.2083 |
| Direct collocation | 200 ms | 17 | 0.02863 | 0.2256 |
| DDP | 50 ms | 119 | 0.00704 | 0.2087 |
| DDP | 200 ms | 29 | 0.02697 | 0.2102 |

These are short-horizon, unloaded results for one apparatus. The fitted
equivalent link has an arbitrary mass/COM split. This evidence cannot
establish accuracy for a loaded manipulator, contacts or motor currents.
