# Validate a RoboPhysics checkout

Run these commands from the repository root. The benchmark code and model are
in the checkout. The wheel contains the simulator. The optional extras install
the tools needed to run comparisons.

```sh
python -m pip install -e '.[fast]'
export NUMBA_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
python -m benchmarks.validation --quick
python -m benchmarks.validation --output build/core.json
```

The default group runs 15 CPU cases without external simulators or data files.
The quick run shortens stacking, grasp, endurance and any selected CUDA tests.
Use the full run to compare with the stored reports.

## Mixed physics checks

Run the first command with the CPU dependencies and the second with
the CUDA extra on an NVIDIA GPU. The groups are independent.

```sh
python -m benchmarks.validation --groups core mixed --output build/mixed.json
python -m benchmarks.validation --groups mixed-cuda --output build/mixed-cuda.json
```

The [CPU report](validation-mixed.json) and [CUDA report](validation-mixed-cuda.json)
record the software versions and the same simulator and benchmark source hash.
The current `mixed-cuda` group also tests a robot pressing a soft pad
under two loads. It checks joint position, speed, vertex velocities and
probe impulses against scalar simulations in all 65 lanes.
These numerical checks measure consistency and convergence. They do not
establish accuracy against a physical robot.

| Case | What the check measures | Recorded result |
| --- | --- | --- |
| Sheet collision | Compare two equal masses with a perfectly inelastic impact at two speeds | Peak velocity error below 1.4 × 10⁻¹⁵ m/s |
| Soft block under a press | Refine the timestep from 100 to 25 µs and account for the table impulse | Compression changed by 4.67 µm over 10 ms |
| Water jet | Match the vertical momentum gained by a sliding box, mesh tool or fixture to the loss in water | Peak imbalance below 1.1 × 10⁻²⁰ N s |
| Adaptive step | Trigger the acoustic limit and compare with two half steps | Identical final particle position and velocity |
| Bond fracture on a soft solid | Pull two particles apart, then maintain contact with the pad | The bond broke and the pad carried a positive load |
| CUDA parity | Compare terminal fields in every lane after 64 steps | Peak pad velocity error below 4.5 × 10⁻¹³ m/s |

The fracture run has two particles, one bond and a 27-vertex pad with
eight contact iterations per step. With float64 and CUDA graph capture,
the RTX A6000 advanced approximately 25,700, 90,800 and 127,000 aggregate
world-steps/s at 32, 256 and 1,024 lanes. The timer includes force
changes and synchronization. It excludes construction, graph capture and
copying the final fields to the host. The scalar and CUDA runs use different
interpreters and dependencies. Treat their times as separate measurements.

## Reference results

The [CPU report](validation-cpu.json) and [CUDA report](validation-cuda.json)
share a source hash and were checked in at
[fd0cc0a](https://github.com/RoboGoGoGo/RoboPhysics/commit/fd0cc0a804c73fb9b106958165e1f2ca13781a34).
Across 24 cases in those runs, 23 passed and one produced a warning.
Run the suite again to evaluate a different revision.
The limits are regression targets for these specific models, inputs,
timesteps and solver settings. Only the three measurement cases use observations
from physical experiments.

**Rolling contact was sensitive to timestep.** For a 0.2 kg sphere of radius
20 mm starting at 1 m/s without spin, the largest spin difference against
MuJoCo was 6.06 rad/s at 26 ms, above the 5 rad/s limit. With the step halved
from 1 ms to 0.5 ms the difference fell to 3.37 rad/s. PyBullet differed by
0.491 rad/s at both steps. At 1 ms, RoboPhysics differed from the ideal
Coulomb solution by at most 0.0000061 rad/s. These simulations use different
contact solvers. A physical rolling experiment would be needed to establish
which best predicts a particular surface.

Both external comparisons apply the same limits at both step sizes. The
1 ms comparison is diagnostic by default. The 0.5 ms comparison is mandatory.
Use `--strict` to require both. The reference run fails that stricter criterion.

| Check | Observed result |
| --- | --- |
| Free fall over 0.8 s | Peak position error fell from 15.70 to 7.85 to 3.92 mm at 4, 2 and 1 ms |
| Uniform rod released at 0.2 and 1.2 radians | Maximum period error of 1.11 microseconds or less |
| Three boxes over 2 s | Peak displacement of 0.064 mm with 64 contact iterations per step |
| Two-finger pinch with friction coefficient 0.5 | A 200 g block slipped at 80% of 1.962 N per finger and held for 1 s at 120% |
| Torque-free rotation over 100,000 steps | Peak relative spin energy error of 8.15 × 10⁻¹⁴ and angular momentum error of 3.66 × 10⁻¹² kg m²/s |
| Electrical and fluid accounting over 100,000 steps | Peak energy imbalance of 1.84 × 10⁻¹⁰ J and water mass drift of 1.42 × 10⁻¹⁴ kg |
| DC motor at no load and 0.15 N m | Speed error below 0.00101 rad/s and current error below 0.000044 A |
| Two-link arm against both engines | Peak joint angle difference below 5 × 10⁻¹⁶ rad for 1,000 steps without contact |
| CPU versus RTX A6000 | Switch states agreed in all 512 stations at every sample. Fluid velocity differed by at most 1.34 × 10⁻⁶ m/s in float32 and 3.58 × 10⁻¹⁵ m/s in float64 |

The [mechanics cases](../benchmarks/validation/mechanics.py) also check impact
impulse and dissipation, sliding distance, static friction, breakaway and the
transition to rolling. The [system cases](../benchmarks/validation/systems.py)
include pressure-driven flow, circuit currents and heating, shear wave decay
and timestep refinement for a spring, drive, cooling and draining tank.
[Joint dynamics](../benchmarks/validation/engines.py) use an independent
two-link mass matrix and gravity and Coriolis equations at 128 seeded states.

## Reproduce the optional comparisons

The CPU reference used Python 3.10 with a PyBullet binary wheel. The CUDA
reference used Python 3.12 on an RTX A6000. Package versions are in each report.
Separate environments can run different groups from the same checkout.

```sh
python -m pip install -e '.[fast,validation]'
python -m benchmarks.validation --groups mujoco pybullet --output build/engines.json
```

The engines run headlessly. The arm comparisons share
[one URDF](../benchmarks/validation/two_link.urdf), initial conditions,
gravity, torque sequence and 1 ms timestep. The rolling tests compare
travel, speed, spin and final speed over 0.3 s with friction coefficient 0.4.
MuJoCo uses an elliptic cone and contact parameters `solref=".004 1"`.
PyBullet uses friction coefficients of 1 on the plane and 0.4 on the ball.

### Measurements

Download these three files once, or supply a directory containing them with
`--data-dir`. The runner checks their SHA-256 hashes before using the data.
It runs offline and records missing or changed inputs as failures.

```sh
mkdir -p build
curl -fsSL https://www.apmonitor.com/do/uploads/Main/tclab_dyn_data1.txt -o build/tclab_dyn_data1.txt
curl -fsSL https://pure.port.ac.uk/ws/portalfiles/portal/23273256/Anssari_Benam_Bucchi_2020_AAM.pdf -o build/treloar-source.pdf
curl -fsSL https://raw.githubusercontent.com/pypr/pysph/1cd3dea9cfaac7d9f1bda2a2491ce4b42a31dbe5/pysph/examples/db_exp_data.py -o build/column.txt
python -m benchmarks.validation --groups core measurements mujoco pybullet --output build/cpu.json
```

| Dataset | Calibration and evaluation | Held-out result and limit |
| --- | --- | --- |
| [TCLab heater](functional.md#reliability-checks) | Fit 200 readings, predict the next 401 | RMS error 0.652 K against 1 K, peak 1.46 K against 2 K |
| [Treloar rubber](deformable-materials.md#measured-rubber-stress) | Fit Gent parameters to uniaxial stress, test biaxial and planar stress | RMS errors 0.890 and 0.367 MPa against 1 and 0.5 MPa |
| [Martin and Moyce liquid fronts](fluids.md#comparison-with-measured-liquid-fronts) | Keep bed drag 0.05 and eight cells per width when doubling the column width | Mean absolute relative error 8.36% against 10%, peak volume drift 3.95% against 5% |

The separate [stress relaxation study](relaxation.md) uses ten elastomer
records. It checks a forecast from the first hour over the following two
hours and compares it with transfer from the other nine materials.

### CUDA

```sh
python -m pip install -e '.[fast,cuda]'
python -m benchmarks.validation --groups cuda --output build/cuda.json
```

The fluid comparison uses the same seeded velocity field on a 16 × 12 × 8
grid and compares density and velocity after 100 steps. The station test
compares every reported field across CPU and CUDA graph execution every ten
steps for 600 steps at 2 ms. It checks that liquid actually transfers.
Agreement tests implementation consistency for these workloads.

## Read a report

Use `--all` when the data, optional packages and GPU are available in one
environment. Otherwise choose groups explicitly. Progress goes to standard
error and the JSON goes to standard output unless you give an `--output` path.

- Each case includes measured errors, limits, status and elapsed time. Times
  can include compilation and setup. The `not_run` list identifies omitted groups.
- A failed metric, empty or nonfinite measurement, missing requested dependency
  or exception fails the run. The runner continues to collect the other cases.
- Exit code 0 means the selected checks were accepted. Exit code 1 means a
  failure or, with `--strict`, a warning. The JSON records both `accepted` and
  the separate counts so callers can distinguish a warning from a clean run.
- The source digest covers Python and URDF files under `robophysics/` and
  `benchmarks/`. The environment section records Python, platform and package
  versions. Check these and the `quick` flag before comparing results.

[Documentation index](README.md) · [RoboPhysics quickstart](../README.md#install-and-run)
