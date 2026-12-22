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

Run `python -m benchmarks.measured_hinge` from the repository. It caches four
[DFKI pendulum logs](https://github.com/dfki-ric-underactuated-lab/torque_limited_simple_pendulum/tree/dbd72be94453939a75e0833ab0da00816daa1329/results)
in build/ and checks their SHA-256 digests. Only data_measured.csv is used.
The iLQR record fits inertia, peak gravitational torque, viscous and dry
friction with `fit_hinge(time, angle, speed, torque, window=20)`. Integrating
the torque equation avoids differentiating quantized speeds. The fit uses
overlapping windows without reversals and estimates 0.16361 kg m²,
3.24449 Nm, 0.02761 Nm s/rad and 0.07340 Nm respectively.

Three other controllers provide separate evaluation records. Start each
nonoverlapping window at the measured state, integrate the rigid solver with
trapezoid-averaged measured torque at the logged timestamps, then score the
first endpoint at or beyond the horizon. No feedback within a window.

| Log | Horizon | Windows | Angle RMS (rad) | Speed RMS (rad/s) |
|---|---:|---:|---:|---:|
| Direct collocation | 50 ms | 68 | 0.00708 | 0.2083 |
| Direct collocation | 200 ms | 17 | 0.02863 | 0.2256 |
| DDP | 50 ms | 119 | 0.00704 | 0.2087 |
| DDP | 200 ms | 29 | 0.02697 | 0.2102 |

The [full replay report](held-out-hinge.json) adds a third evaluation log,
500 ms windows, bias and absolute-error percentiles. Reproduce it with
`python benchmarks/measured_hinge.py`. The no-loss comparison removes
damping and dry friction from the fitted model without refitting inertia.

| Held-out log at 500 ms | Windows | Fitted angle RMS (rad) | No-loss angle RMS (rad) |
|---|---:|---:|---:|
| Direct collocation | 7 | 0.0666 | 0.1316 |
| DDP | 11 | 0.0824 | 0.1569 |
| Energy shaping | 39 | 0.9290 | 0.9587 |

The energy-shaping error is large even with dissipation. Treat this
as a failed transfer case. These are short-horizon, unloaded log replays. The fitted
equivalent link has an arbitrary mass/COM split. This evidence cannot
establish accuracy for a loaded manipulator, contacts or motor currents.

The [fixed-step hardware check](validation.md#held-out-robot-and-rubber-measurements)
also replays these logs with the most recent torque sample, compares
against zero torque and locates the largest angular impulse residual.

## Sphere coast

`ContactPair(friction=0.46, rolling=0.014, spinning=0.009)` illustrates
dimensionless coefficients for a free sphere against the floor or a fixed
shape. Set the pair by site name. Defaults are zero. After the linear
contact solve, each normal impulse J supplies separate angular budgets
of coefficient × radius × J. Each opposes its component of angular
velocity and stops at zero. The split can leave one step of rolling slip.
Wrench channels include both torques. Contact events report transverse
rolling impulse as a world-space vector and axial spin as a scalar in N m s.

For a level solid sphere coasting under gravity, call
`pair, rms = fit_resistance(time, speed, spin, radius=r, friction=mu)`
with seconds, horizontal m/s and signed axial rad/s. Use a straight,
no-slip segment before either motion stops. Friction must be known
separately. The slope of speed estimates rolling via the effective mass
1.4 m and axial deceleration estimates spin via inertia 0.4 m r².
These coefficients have synthetic checks at 2, 1 and 0.5 ms. The hinge
records contain no sphere or gripper measurements.

## Motor and robot recordings

Use `SeriesMotor(current_limit=..., derate_start=..., shutdown=..., ...)`
for ideal four-quadrant current control. The limit in amperes rolls off linearly
between the two winding temperatures in kelvin. Cooling restores drive authority.
The rotor and spring keep moving at zero current. The limited model logs
`arm.available_current` for the last tick and cumulative Joules of winding
loss in `arm.copper_energy`. It assumes the regulator can enforce its current
bound instantly, including when back-driven.

`robophysics.identification.fit_series_motor` fits one axis at a time. Use actual
voltage and transmitted effort over T intervals, with T+1 measurements of
current, temperature, motor angle and rate, joint angle and rate. Supply the
gear ratio, sample period and voltage rating. Use a Boolean mask to exclude
intervals with clipping. Vary speed and load and include warm-up and cooling.
The recovery check uses synthetic measurements from the same integration rule.
Real sensors need independent calibration and timing checks.

Run `python -m benchmarks.measured_robots` with SciPy to reproduce the
[recorded evaluation](robot-eval.json). Downloads are checked against SHA-256
digests before parsing. The [SARCOS arm split](https://gaussianprocess.org/gpml/data/)
measures held-out inverse dynamics prediction by `fit_torques`. The denominator
for each normalized error is the test MSE of the training mean. The
[Go1 logs](https://github.com/MichaelMarav/ProbabilisticContactEstimation/tree/8977bbd6bc027341b547e55c1c7416eda1392001)
use a hysteresis rule fitted on normal ground and carried unchanged to the two
other surfaces. Duty and rising edges are estimates with no independent contact
labels. Only the force channel is used. The simulated dog has its own thresholds
of 1 and 4 N for release and engagement. Neither recording supplies matching
commands, geometry and states to test forward simulation.
