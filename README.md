# RoboPhysics

RoboPhysics simulates articulated robots, rigid payloads, thin sheets and fluids
in Python using SI units. The core requires NumPy. The optional CPU backend
compiles the same functions with Numba.

## Run a complete Panda experiment

With Git, uv and a working headless EGL display, put the three repositories
side by side. The launcher resolves its dependencies in an isolated Python
environment. The first run also compiles the numerical kernels.

```sh
git clone https://github.com/RoboGoGoGo/RoboPhysics.git robophysics
git clone https://github.com/RoboGoGoGo/RoboScenario.git roboscenario
git clone https://github.com/RoboGoGoGo/RoboPolicy.git robopolicy
cd robophysics
uv run --script scripts/panda_pipeline.py run runs/transfer --seed 500 --train-layouts 8 --test-layouts 4
```

Open `runs/transfer/evaluation/review.html` in a browser. Select a layout and
instruction to compare synchronized frames and force traces. Inspect the
numerical results in `summary.json` and `evaluation/report.json`. Every
placement starts with open fingers above the table. The score requires
sustained support during lift, release and a settled object at the target.

RoboScenario records independent attempts for two target colors, a
keep-still command and a weak-grip control. Target colors alternate sides
across layouts. Replay checks saved states, contact forces and applied
joint efforts. RoboPolicy fits a trajectory regressor on the successful
training recordings and compares it with a per-instruction mean on reserved
layouts. The learned component uses the initial RGB frame, fixed color
segmentation and three exact instructions. Joint feedback tracks its
predictions. The visual policy cannot replan after a slip.

Use `--resume` with the same options to recover a run. These commands
check existing recordings or execute individual stages.

```sh
uv run --script scripts/panda_pipeline.py audit runs/transfer/episodes --replay
uv run --script scripts/panda_pipeline.py compare runs/transfer
uv run --script scripts/panda_pipeline.py train runs/transfer/episodes runs/second.json
uv run --script scripts/panda_pipeline.py evaluate runs/transfer/episodes runs/second.json runs/second-eval
uv run --script scripts/panda_pipeline.py review runs/transfer/episodes runs/second-eval runs/second.html
```

The main run uses the rigid solver below and renders the camera with
MuJoCo. The optional `compare` command re-executes both policies' recorded
Cartesian targets with MuJoCo dynamics and a shared joint-feedback controller.
Inspect `evaluation/reference.json` for differences in payload motion
and success. This compares two solvers under the same simplified geometry.
Neither establishes performance on physical hardware.

### Select an object and destination

```sh
uv run --script scripts/panda_pipeline.py run runs/choice --two-packages --train-layouts 8 --test-layouts 4 --seed 501 --replay-workers 4
uv run --script scripts/panda_pipeline.py compare runs/choice
```

This run counterbalances red and green package positions independently
of blue and orange target positions. Each start has four transfers,
keep-still and a weak-grip control. Moving the unrequested package by
1 mm, rotating it by 2 degrees or making contact with it at 0.05 N or
more fails the transfer. The independent comparison places both free
packages in MuJoCo, matches pairwise friction and reports the maximum
position difference across both trajectories. The camera and five
instruction strings are fixed. Replay workers check full episodes on
separate CPU processes.

With seed 501, RoboScenario `46351b2`, RoboPolicy `bc0c79d` and MuJoCo
3.3.7, all 72 recordings replayed, including 12 failed weak grips.
The model trained on 40 successful episodes. On four other layouts the RGB
policy completed 16/16 transfers and 4/4 keep-still trials. The instruction
mean completed 0/16 and 4/4 respectively. MuJoCo agreed on all 40 verdicts.
The largest difference in package position across the RGB trials was
4.05 mm. These are results for this split and contact geometry.

### Contact sensitivity and parallel collection

On Linux with EGL, `--workers` sets the number of independent renderers.
Reduce it to fit available GPU memory. `--replay-workers` controls CPU
verification. Both default to one. The following commands use 96×96 RGB
frames and generate separate datasets for the two contact settings.

```sh
export OPENBLAS_NUM_THREADS=1 NUMBA_NUM_THREADS=1
uv run --script scripts/panda_pipeline.py run runs/rigid --seed 7300 --two-packages --train-layouts 8 --test-layouts 8 --size 96 --workers 6 --replay-workers 8
uv run --script scripts/panda_pipeline.py compare runs/rigid
uv run --script scripts/panda_pipeline.py run runs/compliant --seed 8200 --two-packages --compliant-pads --train-layouts 8 --test-layouts 8 --size 96 --workers 6 --replay-workers 8
uv run --script scripts/panda_pipeline.py compare runs/compliant
```

With rigid contacts, one red-to-orange grasp on layout 7310 tilted the
package by 22.8 degrees. The placement error reached 12.22 mm, above the
12 mm limit. The reference solver passed this case. Re-executing the same
controls with the optional per-point spring and damper gave 1.31–1.34 mm
error across timesteps of 0.5, 1 and 2 ms and 24, 48 and 96 iterations.
This case informed the choice to test compliance on separate layouts.

The fresh seed 8200 run used RoboPhysics `a06fef6`, RoboScenario `0ecedad`
and RoboPolicy `5f02ff2`. All 96 recordings replayed, including 16 failed
weak grips. On eight held-out layouts the RGB policy completed 32/32
transfers and the image-blind mean completed 0/32. Both completed 8/8
keep-still trials. The largest RGB placement error was 5.88 mm. MuJoCo
agreed on all 80 verdicts with a maximum trajectory difference of 1.40 mm
across the two packages. The two runs use different layouts and fitted
policies, so their success rates alone cannot isolate the effect of pad
compliance. The spring and damper still require hardware calibration.

### Reproduction record

The seed 500 run above used RoboScenario `84f8626`, RoboPolicy `0afa273`
and MuJoCo 3.3.7. The collector replayed 48 episodes, including 12 failed
weak-grip controls. The fit used 24 successful recordings from eight
training layouts. Four other layouts were reserved for evaluation.

| Controller | Placement | Keep still | Largest difference in payload position between solvers |
| --- | ---: | ---: | ---: |
| RGB trajectory regression | 8/8 | 4/4 | 5.63 mm |
| Per-instruction average | 0/8 | 4/4 | 22.85 mm |

The reference comparison used matched pairwise friction. Both solvers
gave the same verdicts on these 24 trials. The separate near-threshold
grasp comparison below includes a disagreement. This dataset covers
a single package geometry family and fixed camera setup.

## Install and check

```sh
python -m pip install -e '.[fast,validation]'
python -m unittest discover -s tests -v
NUMBA_DISABLE_JIT=1 python -m unittest discover -s tests -v
```

## Articulated dynamics

The solver handles fixed-base trees of rigid links, welded bodies, revolute
and prismatic joints. It projects link inertia, gravity and velocity-dependent forces into
joint space, solves for acceleration and integrates with semi-implicit Euler.
It takes joint torques directly. Contacts, joint limits, actuator dynamics,
and constraints between branches are excluded.

```python
import mujoco
from robophysics.arm import Arm, rollout

arm = Arm.from_mujoco(mujoco.MjModel.from_xml_path("arm.xml"))
# q and v have shape (batch, joints), tau has shape (batch, steps, joints).
states = rollout(arm, q, v, tau, dt=0.001, refresh=1)
positions = states[:, :, 0]
velocities = states[:, :, 1]
```

MuJoCo is optional for model import and independent validation. The importer
expects one or zero joints per body, zero reference positions and joints at
body origins. For models with dry joint friction the importer requires
explicit opt-in to omit it via `ignore_frictionloss=True`. The rollout runs
independently of MuJoCo and returns every post-step state.

### Accuracy and throughput

Run from the checkout with an arm MJCF, such as robosuite's Panda robot XML.
The model and its assets must be available locally.

```sh
OPENBLAS_NUM_THREADS=1 NUMBA_NUM_THREADS=8 python -m benchmarks.arm path/to/robot.xml
```

The benchmark samples 64 initial states and torque sequences with seed 42.
It compares poses, accelerations and 200 steps of motion against MuJoCo with
constraints (including joint friction), contacts and actuation disabled and
explicit damping. It fails on a mismatch
in full mode. Timings compare the native MuJoCo rollout pool with RoboPhysics
using the same thread count (`--threads`, default 8), reporting median warm
throughput over five batches including trajectory output. They exclude model
import and compilation. MuJoCo returns extra time and sensor channels where
applicable. Only joint states are compared. Wall-clock results depend on the
host and workload.

At `refresh=1` the solver rebuilds dynamics every step. Larger values reuse
the factored mass matrix and gravity and velocity bias across the specified
number of steps. Torques and damping still change every step. Check trajectory
error on the intended workload before using this approximation. Agreement in
free space does not establish contact accuracy or real-world performance.

## Rigid manipulation

`robophysics.rigid.step` advances the robot and one freely translating and
rotating uniform box or sphere. Robot contact geometry consists of spheres
attached to links. The payload can also contact a horizontal table. A
projected Gauss-Seidel solve handles inelastic impact, Coulomb friction,
joint stops and dry joint friction. There is no attachment constraint.

```python
from robophysics.contact import Sphere
from robophysics.rigid import Body, step

payload = Body(0.2, center, half_extents=(0.016, 0.02, 0.025), friction=0.5)
pads = [Sphere(link, offset, 0.005) for link, offset in pad_geometry]
q, v, impacts = step(arm, q, v, effort, 0.001, payload, pads, floor=0.,
                     limits=joint_ranges, frictionloss=dry_friction)
```

Positions and velocities on the payload update in place. Impulses are in
world coordinates and act on the payload. Contact friction is the geometric
mean of the two coefficients. The optional `slip_speed` gives dry joint
friction a linear transition near zero velocity in rad/s or m/s. Its default
of zero allows static friction. Use timesteps small relative to the time
to cross a contact feature. Robot links cannot collide with each other.
Pad contact with the table reports
`Impact.pad_table=True` separately from contacts with the payload.

Use `step_scene(arm, q, v, effort, dt, bodies, pads, floor=height)` from
`robophysics.rigid` for several moving objects. Supply distinct `Body`
instances in a stable order. Optional `forces` and `torques` have shape
`(len(bodies), 3)` in world coordinates. The solver applies a shared set
of constraints so a push can move a neighbor and a stack can transmit load
to the table. Each impulse acts on `bodies[hit.body]` unless it is a
pad-table contact. For a pair, `bodies[hit.other]` receives the opposite
impulse at the same point. Both indices can be zero, so check against `None`.

Sweep and prune bounds candidate pairs using translation and rotation.
The narrow phase uses sphere distances or oriented box separating axes
with clipped faces and edge contacts. Contacts use the current geometry
and predicted normal motion. Fast grazing impacts can still be missed.
Check timestep and solver iteration convergence for the intended load.

For scenes without a robot, use `step_bodies(bodies, dt, gravity=(0,0,-9.81))`.
It advances the free bodies in place and returns the list of contact impulses.
The same floor, forces, torques, liquid and tank origin options apply.
The free-body call defaults to 64 iterations for stacked loads. The
articulated solver defaults to 32, and the Panda environment uses 24.

For more than two free bodies, each contact stores columns for the robot
and at most two interacting solids. With a fixed robot, row storage grows
linearly with active contacts. Dense clusters can still produce many
candidate pairs. Broad phase and manifold generation run on CPU.

For feedback control, pass a callable as `effort`. It receives the current
mass matrix, bias vector, link origins and rotation matrices in that order.
Treat these arrays as read-only and return a finite vector of joint efforts.
Panda uses this interface to share one dynamics calculation between control
and integration. Before assembling contact constraints the solver bounds
the closing speed of each pad relative to the moving object and table.

### Pad compliance

Pass `pad_compliance=PadCompliance(stiffness=40000, damping=20)` to
`rigid.step`, `rigid.step_scene` or `Panda`. Import `PadCompliance` from
`robophysics.rigid`. Each pad contact uses an implicit unilateral spring
and damper in the normal direction. Positive compression can share the
load across adjacent probes. The Coulomb limit uses the resulting normal
impulse. Free-body pairs and body-table contacts retain rigid response.
The default `None` preserves the original rigid pad model.

Stiffness in N/m and damping in N s/m apply per contact point. At the
example stiffness a single contact supports 10 N at 0.25 mm compression.
Calibrate these parameters against a measured force-displacement curve
for the pad geometry and probe count in use.

### Running the Panda

Install with `python -m pip install -e '.[panda]'` for compiled kernels.
The default Panda uses a built-in articulated model. It needs only NumPy
to initialize and simulate, with no asset directory or external simulator.
The numeric parameters follow the robosuite 1.5.2 Panda and gripper
descriptions for trajectory compatibility. See `LICENSE-robosuite.txt`.
Use `env.articulation` for joint limits, friction, link and joint names.
For existing assets, `Panda(assets=path)` can read the local arm and
gripper XML directly. The `Articulation.from_mjcf` reader accepts explicit
fixed-base trees with named, bounded hinges and slides, radian units,
quaternion frames and diagonal inertias. It rejects unsupported dynamics
such as tendons and joint springs. Geometry is independent of inertia.
RoboPhysics advances the robot and payload. The controller takes a tool
center target in world metres and a signed closing force per finger in N.

```python
from robophysics.panda import Panda

env = Panda()
obs = env.reset(xy=(0.32, -0.015), mass=0.12)
initial = env.snapshot()
obs, applied = env.advance([0.32, -0.015, 0.385, -6.0])
env.restore(initial)
obs, applied = env.advance(applied[0], mode="effort")
```

One call advances 20 steps of 2 ms by default. `applied` contains each
actual nine-joint effort. Effort mode holds one vector over the interval.
`obs["forces"]` gives average normal forces for the left and right pads
on the payload, the table on the payload and the table on the pads.
Object pose and velocity are privileged simulator state. Snapshot and
restore branch the full mutable state within the same model and settings.
Contact proxies cover the finger pads. Other link geometry is visual only.

`env.reset(extra_bodies=[...])` copies additional `Body` instances into
the simulation. In a multi-object scene, observations also include
`body_position`, `body_rotation`, `body_velocity`, `body_angular_momentum`
and `body_forces` with the object index first. Index zero is the original
payload. Each force row reports left pad, right pad, table support and
summed normal load from other objects in newtons. The original `forces`
array keeps its pad-table channel. Snapshots include all objects.

### Panda contact comparison

Use the standalone Panda arm and Panda gripper XML files from robosuite.
The benchmark assembles their joint and inertia trees, substitutes spherical
finger pads and runs the same feedback controller in RoboPhysics and MuJoCo.
Both simulations start with the pads touching the box. A 50 mm wrist lift
is commanded. A held box must remain at least 40 mm above its initial height
throughout the final 100 ms. The check covers retention after contact.
It does not evaluate acquisition, perception or policy learning.

```sh
python -m benchmarks.panda path/to/robot.xml path/to/panda_gripper.xml
python -m benchmarks.panda path/to/robot.xml path/to/panda_gripper.xml --dt 0.0005
python -m benchmarks.panda path/to/robot.xml path/to/panda_gripper.xml --no-dry-friction
```

A local comparison against MuJoCo 3.17.0 found agreement on eight of nine
hold outcomes at both 1 ms and 0.5 ms. With a 400 g box, friction 0.5 and
4 N of finger effort, RoboPhysics predicted a slip and MuJoCo predicted a
hold. Removing dry joint friction in both solvers gave nine agreements at
1 ms. Joint friction and contact compliance affect the result near the
threshold. Neither simulator establishes the physical outcome.

## Cloth and paper

`Sheet(vertices, faces, material)` in `robophysics.sheet` takes an oriented
triangle mesh with vertices in metres and zero-based indices. Vertex masses
come from incident triangle areas. XPBD constraints penalize edge extension
and signed dihedral bending. Set a finite yield angle for permanent folds.

```python
from robophysics.sheet import Material, Sheet
from robophysics.flow import Current

material = Material(areal_mass=0.08, thickness=0.0001, stretch=1000,
                    bending=0.005, yield_angle=0.3)
sheet = Sheet(vertices, faces, material)
sheet.pinned[gripped_indices] = True
wind = Current(density=1.2, velocity=(0, 0, 2))
sheet.targets[gripped_indices] = next_positions
sheet.step(0.001, iterations=8, floor=0, fluid=wind)
```

The example coefficients are illustrative. Calibrate stiffness for the
mesh resolution and material. Stretch is in N/m, bending in N m/rad, yield
in radians and areal mass in kg/m². Omitting yield gives elastic bending.
The horizontal floor is frictionless. Driven pins prescribe motion and
imply an existing attachment. Tearing, anisotropy and individual fibers
are outside this model.

### Contact between layers

Pass `self_friction=0.3` to `Sheet` to enforce the material thickness between
layers with Coulomb friction. Use zero for frictionless contact. The default
`None` skips self-contact. The mesh can include disconnected pieces.
The solver sweeps nonincident vertex-face and edge-edge pairs, advances
along their predicted paths to find the contact normal, then projects
normal and tangential corrections alongside stretch, bending and robot loads.
Contact uses the same vertex masses and zero inverse mass for driven pins.

Start with separated layers and thickness small compared with edge lengths.
The solver fixes contact features after the first projection in each step.
Large corrections later in that step can create missed contacts. Intersecting
initial geometry and incompatible pin targets cannot be reliably resolved.
Check separation under step refinement for tight folds and heavy loads.

## Robot and sheet contact

`robophysics.contact.step` couples a single articulated tree to a sheet.
Supply spherical contact geometry in link-local coordinates. The solver
locates closest points on triangles and applies normal and Coulomb friction
impulses to the vertices and through the robot's point Jacobian. It updates
the sheet and optional fluid in place. Each returned contact reports the
sphere, face, normal toward the sheet and impulse delivered to the sheet.

```python
from robophysics.contact import Sphere, step

pad = Sphere(body_id, (0., 0., 0.), radius=0.015, friction=0.5)
q, v, contacts = step(arm, q, v, joint_effort, 0.001, sheet, [pad],
                      iterations=12, limits=joint_ranges, frictionloss=dry_friction)
```

Here `q`, `v`, `joint_effort` and the optional `frictionloss` are vectors,
one element per joint. Optional `limits` has shape (joints, 2). Dry
friction magnitudes and effort use N for slides and N m for hinges. Contact
geometry and Jacobians are linearized at step start. Use small displacements
relative to pad radius and mesh spacing. The solver lacks continuous
collision detection and rigid link-to-link contact. The contact step and
batched free-space rollout are separate execution paths.

### Mesh and timestep sensitivity

Run the indentation benchmark with an arm MJCF and a named moving body.
It places a spherical probe at the body origin, applies a smooth load via
joint torques to press a clamped sheet, and disables gravity to isolate
the response. It records the impulse, deflection and residual penetration
on active contact faces. Timing includes post-step measurements.

```sh
python -m benchmarks.contact path/to/robot.xml --body right_hand --n 24 --duration .2 --iterations 12 48 96
python -m benchmarks.contact path/to/robot.xml --body right_hand --n 24 --duration .2 --iterations 12 48 --warm-start 1
```

Compare forces across step sizes, iteration counts and mesh densities.
Similar deflection alone can hide large differences in impulse. This is
a numerical convergence check. Physical material calibration and comparison
with measured forces remain open.

Set `Sheet(..., warm_start=1.)` to seed the stretch and bending solve with
the previous step's constraint forces. The displacement prediction scales
with the square of the current timestep. Fractions between 0 and 1 damp
the prediction. The default is 0. Compare against a refined solve for
rapidly changing loads. Call `sheet.clear_forces()` after discontinuous
state edits. A warm-started simulation has history beyond positions and
velocities.

## Air and liquid

`robophysics.flow` provides two levels of approximation. Both use quadratic
drag normal to each triangle and hydrostatic buoyancy based on displaced
thickness. Neither resolves a boundary layer or models absorption.

* `Current` prescribes uniform velocity. An optional fixed horizontal level
  applies loads only to triangles whose centroids are submerged.
* `Fluid(shape, dx, dt, density, viscosity, velocity)` evolves a periodic 3D
  single-phase flow with a D3Q19 lattice Boltzmann solver and BGK relaxation.
  Use density in kg/m³, kinematic viscosity in m²/s, cell width in m and
  timestep in seconds. Velocity may be a vector or an array of shape
  `(nx, ny, nz, 3)`. `fields()` returns density and velocity at cell centers.
  `step()` advances the grid alone. Passing it to `sheet.step` instead advances
  both once, interpolating velocities and returning drag to the same eight
  cells. Buoyancy is an external hydrostatic load.

Choose a low lattice speed (well below 0.1 cells per step) and check grid
and timestep convergence. The relaxation time in steps is
`0.5 + 3 * viscosity * dt / dx**2`. Values very near 0.5 can be unstable.
The periodic solver models a filled domain. Use the particle solver below
for a moving free surface. The two solvers do not exchange air and water.
Compressible gas dynamics and turbulence closures are outside their scope.

The local checks include a finite-difference hinge gradient, plastic memory,
neutral buoyancy, shear-wave decay, conservation of fluid mass, and drag
momentum exchange between the sheet and grid.

### CUDA periodic flow

On Linux with a supported NVIDIA GPU, install the optional CUDA dependencies.
The CPU path remains available without PyTorch or Triton.

```sh
python -m pip install -e '.[fast,cuda]'
python -m unittest discover -s tests -p test_cuda_flow.py -v
NUMBA_NUM_THREADS=4 python -m benchmarks.flow --side 96 --steps 100 --backend cpu float64 float32
```

Use `robophysics.cuda_flow.CudaFluid` with the same arguments as `Fluid`.
The optional keywords are `device="cuda"` and `precision="float64"`.
Use `precision="float32"` for lower memory use. Compare mass drift and
velocity errors over the intended time horizon. Grid populations stay on
the device between steps. `fields()` returns NumPy arrays. Sheet coupling
transfers the sampled cell populations and their reaction impulses. The
sheet solver still runs on CPU. A failed stability check raises before
the new grid replaces the last valid state.

One 96³ shear-wave run with five warm-up steps and 100 timed steps gave
the following results. The GPU used an RTX A6000, PyTorch 2.7.1 and
Triton 3.3.1. Timing includes the stability check at every step and
excludes initialization, JIT compilation, field export and sheet coupling.

| Backend | ms per step | Relative mass error | Maximum shear velocity error (m/s) |
| --- | ---: | ---: | ---: |
| CPU, four Numba threads | 43.65 | 8.66e-15 | 1.14e-5 |
| CUDA float64 | 1.07 | 2.22e-16 | 1.14e-5 |
| CUDA float32 | 0.30 | 1.76e-6 | 1.20e-5 |

The timing applies to a filled periodic grid. Free-surface liquid,
rigid contacts and robot control use separate solvers.

## Moving liquid surfaces

`robophysics.liquid.Liquid` advances equal-mass material points on a dense
Cartesian grid with quadratic affine particle-in-cell (APIC) transfers.
The stress uses compression-only pressure, an artificial sound speed and
Newtonian viscosity. Tank walls and moving spherical boundaries are free-slip.

```python
from robophysics.liquid import Boundary, Liquid

water = Liquid(points, particle_volume, cells=(48, 32, 32), dx=0.005,
               density=1000., sound_speed=10., viscosity=1e-6)
tool = Boundary(center, radius=0.02, velocity=velocity)
reaction_impulses = water.step(0.0001, boundaries=[tool])
```

The tank spans zero to `cells * dx` on each axis. Start with regularly spaced
particles and set `particle_volume` to spacing cubed. Positions, velocities,
affine velocity gradients and ratios of current to original particle volume
are available as `x`, `v`, `gradient` and `ratio`. The grid is rebuilt each
step. Update prescribed boundary poses each step. Reaction impulses are
in N s. Use a boundary radius spanning several grid cells.

For two-way coupling, `step_liquid` takes the same robot state and collision
spheres as the sheet contact solver. It maps each grid impulse through the
robot's inverse joint inertia, updating the velocity of all linked spheres
during the grid pass. The optional tank origin is expressed in world metres.

```python
from robophysics.contact import step_liquid

q, v, impulses = step_liquid(arm, q, v, joint_effort, 0.0001, water, [pad],
                              tank_origin=tank_origin)
```

This coupling uses frictionless normal response and one grid pass. Optional
joint stops and dry friction are applied afterward. The sheet and particle
liquid currently advance in separate solves.

Pass `liquid=water, tank_origin=origin` to `rigid.step` or
`rigid.step_scene` to include free spheres and oriented boxes alongside
the robot. A single call advances all three systems. The origin locates
the tank's lower corner in world coordinates. Use the liquid timestep
limit, including the rim speed of rotating boxes. Grid nodes inside each
solid exchange normal impulses using its mass, lever arm and world inertia.
The dry contacts and joint constraints act on the resulting velocities.
Liquid tank walls only confine material points. Supply `floor` separately
for rigid support and keep solids clear of the lateral tank bounds.

After a successful step, `water.body_impulses` has one row per free body,
with linear impulse in N s and angular impulse about its center in N m s.
`water.boundary_impulses` gives the linear impulse on each robot sphere.
These measurements exclude dry contacts. Use geometry several cells thick
and start outside the water. This split update can miss thin surfaces or
leave residual penetration. Verify load and liquid volume under refinement.

`python -m benchmarks.impact` measures the entry of a 64 g box into a
64 g water column over 30 ms in zero gravity, starting 10 mm apart at
1 m/s relative speed. At eight cells per width the peak volume drift fell
from 7.24% at 125 µs to 2.20% at 31.25 µs. The final box velocity changed
from 0.705 to 0.693 m/s. Across all nine grid and timestep combinations,
peak linear momentum error stayed below 1e-14 N s. The velocity and volume
errors remain sensitive to resolution. This is a numerical refinement
check without measured impact loads.

Choose `dt` so that `(sound_speed + max_speed) * dt / dx` stays below 0.4
and `viscosity * dt / dx**2` stays below 0.08. These are stability guards.
The artificial sound speed controls compressibility and computational cost.
Check changes in volume and trajectories under refinement. The solver
omits surface tension, wetting, phase change and surrounding gas pressure.

```sh
python -m benchmarks.liquid --cells 4 6 8
```

This compares a collapsing 0.25 kg column over 120 ms at several grid
resolutions. The front is the 99th percentile of horizontal particle
positions. Volume drift is computed from the particle volume ratios.
Conservation and resolution checks provide numerical evidence only.

### Comparison with measured liquid fronts

The column benchmark uses the two aspect-ratio-two experiments from Figure 3
of [Martin and Moyce (1952)](https://doi.org/10.1098/rsta.1952.0007) as
[digitized by PySPH](https://raw.githubusercontent.com/pypr/pysph/1cd3dea9cfaac7d9f1bda2a2491ce4b42a31dbe5/pysph/examples/db_exp_data.py). Download the pinned source as data.
The benchmark reads numeric literals without importing the file.

```sh
mkdir -p build
curl -fsSL https://raw.githubusercontent.com/pypr/pysph/1cd3dea9cfaac7d9f1bda2a2491ce4b42a31dbe5/pysph/examples/db_exp_data.py -o build/column.txt
python -m benchmarks.column build/column.txt
python -m benchmarks.column build/column.txt --fit
```

The solver uses a thin transverse slice with free-slip side walls, an
instantaneous release and a leading-edge estimate based on the furthest
point plus half the initial point spacing. The score averages the absolute
front-position error divided by the measured position at each observation.
`--fit` chooses a dimensionless coefficient for quadratic bed drag using
only the 28.575 mm column at eight cells per width. The same coefficient
is then evaluated on both widths and all resolutions.

| Column width | Cells per width | Free-slip error | Error with bed drag 0.05 |
| --- | ---: | ---: | ---: |
| 28.575 mm | 4 | 8.26% | 1.78% |
| 28.575 mm | 8 | 11.94% | 3.20% |
| 28.575 mm | 12 | 13.19% | 5.15% |
| 57.15 mm | 4 | 8.19% | 10.22% |
| 57.15 mm | 8 | 10.41% | 8.36% |
| 57.15 mm | 12 | 11.24% | 5.92% |

The fit is sensitive to resolution. At 12 cells per width on the larger
column, peak particle-volume drift increased from 1.30% to 4.21% with
the fitted coefficient. The coarsest grid also gave a worse front estimate
on that column. The default remains `bed_drag=0`. Treat drag as an empirical
approximation for a particular surface and resolution.
