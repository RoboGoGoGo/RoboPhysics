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

## Manipulation checks

Run the CPU group locally or select the CUDA group on a machine with the
CUDA extra and an NVIDIA GPU. Both groups use built-in scenes and seed 37
for the randomized lifts. Add `--quick` to shorten the runs.

```sh
python -m benchmarks.validation --groups manipulation --output build/manipulation.json
python -m benchmarks.validation --groups manipulation-cuda --output build/manipulation-cuda.json
```

The three-finger pickup closes around a 30 mm radius ball. Half the worlds
keep one finger open throughout. Those balls must stay within 5 mm of the
floor resting height. The other balls must reach 110 ± 5 mm and drift by at
most 0.5 mm during a 1.2 s hold. The fingers then open at full lift. The last
five samples check height and vertical speed after the fall. A ball can
still roll horizontally.

The [crate controller](robotics-readiness.md#repeated-grasp-and-release)
repeats each placement without resetting the scene. Half the worlds start
with a weak grip. The check requires exactly those initial misses, successful
recovery, five hold intervals per placement and completion in every world.
It measures vertical slip relative to the mean pad height from the start
of each hold and horizontal drift from the original crate center at every
release. Limits are 2 mm for slip and 5 mm for drift. While the crate is
airborne, its momentum change must match gravity and the two measured pad
reactions within 10⁻⁹ N s per 40 ms interval.

The [CPU report](validation-manipulation.json) covers three placements in
eight worlds. The [CUDA report](validation-manipulation-cuda.json) separates
endurance across 25 consecutive placements from throughput across 2,048
worlds. All 800 endurance placements and 6,144 parallel placements
succeeded. Maximum lateral drift across both runs stayed below 4 µm.
The 2,048-world run averaged 183,012 valid world-steps/s on one RTX A6000.

Statistics accumulate per world without storing the entire lift history. Throughput counts physics steps for valid control intervals and
includes feedback and monitoring. It excludes scene construction and graph
capture. These thresholds test simulator regressions under the stated contact
assumptions. Hardware calibration remains open.

## Integration and contact convergence

Run `python -m benchmarks.validation --groups reliability` to reproduce
the [scalar reliability report](validation-reliability.json). Add `--quick`
to run 20 ticks of each experiment. The tests use the
[diagnostics and adaptive step API](world.md#inspecting-a-scalar-step).

| Experiment | Reference | Recorded result |
| --- | --- | --- |
| 2,000 elastic rebounds over 50 s | A sphere returns to its starting point after two wall hits per tick | Peak position error 3.33 × 10⁻¹³ m with no measured kinetic energy change |
| Four resting boxes over 500 ticks | The floor supports the stack's weight and the contact residual stays below 0.1 mm/s | Peak overlap 0.575 µm and peak center displacement 35.2 µm |
| Spring-driven reversing gears over 5 s | Independent single-coordinate backward Euler integration at the accepted substeps | 573 substeps in 500 ticks with peak energy difference 2.50 × 10⁻¹⁶ J |

The stack starts with four contact passes and may continue to 512. Its
first four passes leave a 7.47 mm/s normal error. Meeting the stricter
limit required an average of 209.4 passes per tick from zero impulses
and 30.0 with `warm_start=True`. With reuse, peak overlap rose to 0.669 µm
and peak displacement fell to 4.18 µm. Both runs enforce identical bounds
on residual, overlap, displacement and total support impulse. Reuse must
also cut the pass count by at least half. The test disables timestep
subdivision to isolate solver convergence. The gear
comparison checks the discrete equations. The spring loses energy to
numerical damping, limited here to 0.003 J per tick.

## Dense contact checks

Run `python -m benchmarks.validation --groups dense --output build/dense.json`
with the CPU dependencies. The [recorded run](validation-dense.json) uses
32 towers of eight blocks each. Alternate bases slide out at 2 m/s on a
frictionless floor. A tilting block can push its base sideways, so the check
tracks the horizontal center of mass of each moving tower. It also compares
the total momentum change with gravity and the measured floor impulses.
After 220 ms, the seven remaining blocks in each disturbed tower were
within 0.075 mm of their expected heights. The untouched towers stayed
within 0.013 mm. The quick run uses eight towers.

The island check places a four-block tower beside 31 individual blocks
on the same floor. The tower needed 128 passes to meet the 0.1 mm/s
normal error limit. Applying 128 passes to every contact took 17,920 row
updates. Stopping each group independently took 3,040 updates and kept
peak overlap below 0.18 µm. This comparison measures solver work, excluding
collision detection and scheduling time.

The articulated check puts 32 two-jaw grippers in one scene. Each jaw
moves along a single axis with joint limits and dry friction. One gripper
holds a 20 g sphere and the others hold 200 g spheres. Reaching the
10 µm/s residual threshold took 32 passes on the light payload and four
on each heavier payload. The solver visited 312 contact rows across the
32 islands. A uniform 32 passes would visit 2,048. Every jaw and payload
velocity matched the corresponding isolated gripper in the recorded run.

The hopper check runs 128 grains for 0.5 s with the slide closed and again
with the slide opening at 0.28 m/s. In the recorded run all grains stayed
above the outlet when closed and all passed through when opened. Peak
overlap reached 7.26% of the grain radius during discharge. The compliant
grain model is separate from the rigid body solver.

## Mixed physics checks

Run the first command with the CPU dependencies and the second with
the CUDA extra on an NVIDIA GPU. The groups are independent.

```sh
python -m benchmarks.validation --groups core mixed --output build/mixed.json
python -m benchmarks.validation --groups mixed-cuda --output build/mixed-cuda.json
```

The [CPU report](validation-mixed.json) and [CUDA report](validation-mixed-cuda.json)
record the software versions and the same simulator and benchmark source hash.
The CPU group now includes a sliding sphere and box on a free sheet.
Both enter at 0.3 m/s horizontally and 0.2 m/s downward. The check compares
the sliding impulse with the inelastic collision prediction and measures
linear and angular momentum about a fixed origin. It also checks for
kinetic energy gain. In the 0.1 ms step, peak angular momentum error fell
from 5.77 × 10⁻⁷ to 5.04 × 10⁻¹⁴ N m s after aligning the friction forces.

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
| CUDA fracture parity | Compare terminal fields in every lane after 64 steps | Peak pad velocity error below 5.3 × 10⁻¹³ m/s |

The fracture run has two particles, one bond and a 27-vertex pad with
eight contact iterations per step. With float64 and CUDA graph capture,
the RTX A6000 advanced approximately 26,200, 94,500 and 127,000 aggregate
world-steps/s at 32, 256 and 1,024 lanes. The timer includes force
changes and synchronization. It excludes construction, graph capture and
copying the final fields to the host. The scalar and CUDA runs use different
interpreters and dependencies. Treat their times as separate measurements.

### Fragment scaling on CUDA

The [fragment report](validation-fragments.json) uses 16 worlds on an
RTX A6000. In eight lanes two halves of a tetrahedral block approach at
0.1 m/s each. The other eight lanes hold an intact block at rest. After
32 steps of 10 µs, the check compares the signed axial separation of paired
corners, verifies momentum and damage, and checks that the intact worlds
stay at rest. The tolerance on final overlap is 10 nm. This test covers
one planar cut and a short impact.

| Tetrahedra per block | World-steps/s | Peak allocation (MB) |
| ---: | ---: | ---: |
| 48 | 3,307 | 21.1 |
| 216 | 1,586 | 66.8 |
| 768 | 863 | 213.5 |

The timer covers float64 CUDA graph replay and synchronization. Peak
allocation measures the increase in PyTorch allocated device memory
during construction, capture and replay. The earlier all-pairs search
at `47d6426` used 1,841 MB and advanced 252 world-steps/s in the
216-element case on the same GPU. Rates are individual runs and vary
with device load. The current solver also permits more lateral slip
between matching corners during the transition to sliding.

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

### Held-out robot and rubber measurements

Run `python -m benchmarks.measured_hinge` once to cache the four
[DFKI recordings](calibration.md#measured-revolute-joint) and download
`treloar-source.pdf` as above. The [hardware report](validation-hardware.json)
uses only these five local files. The runner checks their digests before
reading any samples. Install the validation extra for PyMuPDF.

```sh
python -m benchmarks.validation --groups hardware --output build/hardware.json
```

**Pendulum replay.** Fit the unloaded joint only on iLQR. Start each
nonoverlapping window at a measured position and speed. Two `WorldBatch`
lanes share that initial state. One receives the most recent recorded
torque at each 2 ms tick and the other receives zero torque. Neither
receives state corrections. Linearly interpolate the measured position
and speed only when scoring the exact endpoint.

| Held-out controller | Angle RMS at 50 ms | At 200 ms | At 500 ms | Zero torque at 500 ms |
| --- | ---: | ---: | ---: | ---: |
| Direct collocation | 0.0067 rad | 0.0273 rad | 0.0608 rad | 0.4933 rad |
| DDP | 0.0069 rad | 0.0263 rad | 0.0807 rad | 0.6208 rad |
| Energy shaping | 0.0271 rad | 0.1715 rad | 0.9302 rad | 0.8534 rad |

**Transfer failed on energy shaping.** At 500 ms even the zero-torque
baseline had lower angle error. Halving the timestep gave 0.9303 rad.
To check the measurements independently of the integrator, compute
the measured change in angular momentum minus the trapezoidal integral
of measured torque, gravity and fitted losses. Over sliding windows of
at least 200 ms, this residual peaked at 1.98 N m s between 15.956 and
16.156 s. The other two logs peaked at 0.16 and 0.18 N m s. This
discrepancy leaves the cause unresolved.

All three logs use the same diagnostic targets. Angle RMS limits are
0.02, 0.06 and 0.15 rad at 50, 200 and 500 ms. Speed limits are 0.4,
0.5 and 0.75 rad/s. Exceeding a target or losing to the zero-torque
angle baseline raises a warning. Use `--strict` to reject such runs.
Two numerical checks always apply. Halving the timestep may change
angle and speed RMS by at most 0.01 rad and 0.05 rad/s. The batch
errors may exceed those of the [variable-step scalar replay](calibration.md#measured-revolute-joint)
by at most 0.01 rad and 0.1 rad/s. The two replays use different
torque sampling rules and endpoint times.

**Rubber forces.** Fit Gent elasticity to the 25 uniaxial measurements.
For each held-out stretch, solve for the thickness that makes the normal
stress on the thin face zero. Apply the resulting deformation to a
10 mm tetrahedral cube with a free interior vertex. A gravity-free
`World` step measures the support impulse at the prescribed boundary.
Divide the summed axial impulse on the end face by timestep and current
face area to obtain Cauchy stress. The RMS errors were **0.907 MPa**
over 17 biaxial samples and **0.373 MPa** over 14 planar samples. The
check also bounds the net support force and the transverse traction.

The cube dimensions, density of 1,000 kg/m³ and bulk modulus of 2 GPa
are modeling choices. The dataset constrains tensile stress. It provides
no measurements of fracture, robot contact or dynamic response.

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

The [CUDA contact history run](validation-cuda-history.json) uses 1,024
four-sphere stacks for 64 ticks with independent mass scales from 0.8 to
1.2 per sphere. The fused solver averaged 64 passes starting from zero and
4.94 with history. Peak normal error rose from 3.82 to 4.67 µm/s, below
the 100 µm/s limit. Peak overlap fell from 0.138 to 0.0264 µm. The test
also checks integrated floor impulse against each stack's weight and
requires at least a 50% reduction in passes. These counts measure solver
work and exclude the cost of matching points.

The [parallel gripper run](validation-cuda-robots.json) compares 32 CUDA
worlds against separate scalar worlds. Each world contains 32 grippers
with 64 sliding joints and 32 free payloads. Jaw efforts vary from 2.5 to
3.5 N. The GPU checks 2,544 possible pairs per world and builds 64 contact
rows. Each world takes 312 row updates, the same as its scalar reference.
Applying the maximum 32 passes to all 64 rows would take 2,048 updates.
Peak velocity difference was below 9 × 10⁻¹⁶ m/s and peak residual was
5.69 µm/s or less. These are single-tick accuracy and solver work checks.
They do not measure throughput.

The rollout case changes grip forces on every tick in the same 32-world
layout. Each world uses warm starts and 32 fixed passes. After graph capture
and warm-up, the median of three synchronized 64-tick runs on an RTX A6000
was 10.59 ms per batch step. Timing includes applying the controls and
recording joint positions and velocities on the GPU. It excludes resets,
graph creation and the scalar comparison. All three replays produced
identical traces. For the first world, the peak difference from the scalar
trace was 6.94 × 10⁻¹⁸ m in jaw position and 1.45 × 10⁻¹⁵ m/s or less in
jaw velocity.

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
