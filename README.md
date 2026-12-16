# RoboPhysics

RoboPhysics simulates mechanisms, robots, rigid bodies, elastic solids, sheets and fluids
in Python using SI units. The core requires NumPy. The optional CPU backend
compiles the same functions with Numba.

## Install and run shared tasks

From this checkout, run `python -m pip install .` for CPU or
`python -m pip install '.[cuda]'` for GPU support. The wheel includes a
robot pushing a ball and a powered filling station. The [shared task guide](docs/tasks.md)
shows how to edit a JSON scene, run parallel worlds and sample cameras and
sensors for RoboGoGoGo and RoboScenario.

## Validate the physics

From a source checkout, run `python -m benchmarks.validation --quick` for 15 CPU
checks of mechanics, contact, actuators, fluids, thermal and electrical models.
The [validation guide](docs/validation.md) includes the full endurance runs,
held-out measurements, CPU and CUDA comparisons, and optional MuJoCo and
PyBullet checks. It documents a rolling-contact discrepancy at a 1 ms timestep.

## Assemble physical objects

Build doors, drawers, grippers, screw presses, conveyors, heaters and
powered fluid systems with [named, reusable objects](docs/objects.md).
Use the same physical connections and action names in individual worlds
and CPU or CUDA batches.

Read [calibrated sensors](docs/sensors.md) for contact forces and torques,
touch, pressure, weight, joint state, voltage, current and temperature.
Sensor checkpoints preserve delayed readings and reproducible noise.
Capture [RGB, depth and instance masks](docs/sensors.md#rgb-depth-and-segmentation)
from a single world or a selected batch lane.

## Run a robot with a powered tap and a scale

A rotary robot pushes a tap handle, starting a battery-powered pump.
The controller uses the measured spring displacement and velocity to
close the tap. Run the same feedback loop with three target volumes on
CPU or CUDA.

```sh
python -m robophysics.fill
python -m robophysics.fill --device cuda
```

The [contact and feedback guide](docs/world.md#robot-contact-and-feedback)
explains the physical model, commands, batch support and accuracy checks.

## Create and replay a world

Use `robophysics.world.World` for fixed-step simulation with actions,
observations and JSON checkpoints. This example operates the same dispenser
twice from a saved state. See the [environment guide](docs/world.md) for
custom models, robots, contacts and the replay contract.

```python
import json
from robophysics.functional_examples import make_dispenser
from robophysics.world import World

world = World(make_dispenser(), dt=0.002)
world.step({"fixture.0.effort": 1.0}, steps=150)
checkpoint = json.dumps(world.state_dict(), allow_nan=False)
result = world.step(steps=350)
print(result["tank.1.volume"] * 1e6, "mL")
world.restore(json.loads(checkpoint))
assert world.step(steps=350) == result
```

Use [WorldBatch](docs/world.md#batch-functional-worlds-on-cpu-or-cuda)
to advance thousands of independent functional machines with per-world
controls on NumPy or CUDA. The [validation guide](docs/functional.md#reliability-checks)
includes timestep refinement, energy and water accounting over 100,000 steps,
and a held-out comparison with recorded heater temperatures.

## Functional physics

Build machines that respond to contact, force, power, temperature and pressure.
The CPU components in `robophysics.functional` work with NumPy alone. Run four
examples from the checkout or an installed wheel with the following command.

```sh
python -m robophysics.functional_examples
```

For example, a thermostat disconnects power when the heater reaches 310 K
and reconnects it once the block cools to 300 K.

```python
from robophysics.functional import (
    Battery, Circuit, Conductor, Machine, Resistor, Switch, ThermalMass, Trigger,
)

block = ThermalMass(capacity=10, temperature=293)
battery = Battery(voltage=12, capacity=100, resistance=0.2)
hot = Trigger(block, on=310, off=300)
contact = Switch("+", "element", 0.1, trigger=hot, inverted=True)
heater = Resistor("element", "-", 3, thermal=block)
machine = Machine(Circuit(battery, contact, heater), Conductor(block, 293, 1))

for _ in range(800):
    machine.step(0.05)
print(block.temperature, battery.charge, contact.closed)
```

The [component guide](docs/functional.md) covers robot contact, springs, latches,
lead screws, DC drives, heat transfer, valves, pumps and water tanks. The
[example machines](robophysics/functional_examples.py) show how a button can
run a pump and how a filling cup changes a scale reading.

## Run a complete Panda experiment

Put the three checkouts side by side. Git and uv are sufficient on a CPU
machine. The launcher installs NumPy, SciPy, Numba and Pillow in an isolated
environment. The first run compiles the numerical kernels. RoboPhysics
provides the robot model, dynamics, contact solver and camera. No external
simulator, model download, display server or graphics driver is required.

```sh
git clone https://github.com/RoboGoGoGo/RoboPhysics.git robophysics
git clone https://github.com/RoboGoGoGo/RoboScenario.git roboscenario
git clone https://github.com/RoboGoGoGo/RoboPolicy.git robopolicy
cd robophysics
uv run --script scripts/panda_pipeline.py run runs/choice --two-packages --compliant-pads --seed 9250 --train-layouts 8 --test-layouts 8 --size 96 --workers 6 --replay-workers 8
```

Open `runs/choice/evaluation/review.html` locally for synchronized frames
and force traces. See `summary.json` and `evaluation/report.json` for
trial outcomes. Each layout has four transfers, a keep-still command and
a deliberately weak grip. Package and destination colors swap sides
independently. Scoring checks lift, support, release and settled placement.
Moving the unrequested package by 1 mm, rotating it by 2 degrees or applying
0.05 N of contact force to it also fails the trial.

RoboScenario replays the controls and checks states, efforts, forces, RGB,
depth and instance IDs. RoboPolicy fits trajectories on successful training
episodes using fixed color segmentation and the initial RGB frame. Joint
feedback tracks the predicted commands. The policy accepts five exact
instructions and cannot replan after a slip. A per-instruction average
provides an image-blind baseline.

The command above produced 80 successful recordings and 16 failed weak
grips. All 96 replayed. The fit used 40 training episodes. On eight held-out
layouts the RGB policy completed 32/32 transfers and the baseline completed
0/32. Both passed 8/8 keep-still checks. This evaluates a fixed camera and
package family in simulation. Physical pad parameters still need calibration.

Omit `--two-packages` for one package and three instructions. Omit
`--compliant-pads` for rigid pads. Collection and replay use independent CPU
processes, each defaulting to one worker. Use `--resume` with identical
settings after interruption. Start a new directory for a different camera
or contact model. Legacy RGB-only collections support dynamics replay and
offline review.

```sh
uv run --script scripts/panda_pipeline.py audit runs/choice/episodes --replay
uv run --script scripts/panda_pipeline.py verify runs/choice --factor 2 --workers 4
uv run --script scripts/panda_pipeline.py train runs/choice/episodes runs/second.json
uv run --script scripts/panda_pipeline.py evaluate runs/choice/episodes runs/second.json runs/second-eval
uv run --script scripts/panda_pipeline.py review runs/choice/episodes runs/second-eval runs/second.html
```

### Evaluate a checkpoint in a room

Train with full arm contacts and finite finger patches. Supply a numeric
RoboScenario room snapshot and a base pose in metres and radians. Choose
the base height so that the intended work surface is 0.36 m above it.
The commands below use a living-room snapshot and a table at z = 0.618 m.
Room snapshots are separate inputs and are not included in the wheel.

```sh
uv run --script scripts/panda_pipeline.py run runs/links --two-packages --link-collisions --finite-pads --seed 9900 --train-layouts 8 --test-layouts 4 --size 96 --workers 8 --replay-workers 8
uv run --script scripts/panda_pipeline.py room runs/links path/to/native.npz runs/edge --origin 2.17 -1.485 0.258 --approximate --seed 10100 --layouts 4 --workers 8 --save-traces
uv run --script scripts/panda_pipeline.py room runs/links path/to/native.npz runs/edge --origin 2.17 -1.485 0.258 --approximate --seed 10100 --layouts 4 --workers 8 --verify
```

The room command removes the implicit plane and uses the same fixed
geometry for contact and sensing. Use `--yaw` for a rotated base.
`--approximate` allows bounding boxes for unsupported shapes. Movable
fixtures are omitted unless `--freeze` is requested. Each layout has new
seeds, paired starting states and three controllers. The third controller
checks the initial depth image at the RGB policy's predicted release,
using the known work height and a 32 × 44 mm package footprint. It holds
position on refusal. Only the evaluator reads fixture IDs and raycasts.

On four layouts per setup with the same checkpoint and seeds, the RGB
policy placed 16/16 packages on each of a bedroom desk, laundry counter
and centered living-room table. Moving the base 235 mm along the table
put eight targets beyond its edge. RGB placed 8/16 and dropped eight.
The depth check retained the eight successes and refused eight, with
zero drops and no refusals on the centered setups. The image-blind mean
placed 0/16 in each setup. This tests repeated layouts with synthetic
goal colors and ideal depth. It does not test hardware transfer.

`report.json` retains failures, refusals, maximum downward displacement
and checksums. Verification repeats prediction, simulation and rendering
and checks every recorded array. Use the same numerical environment for
exact comparisons.

### Timestep sensitivity

On `run` or `collect`, choose `--physics-hz 500` (default), `1000` or
`2000`. The camera and Cartesian setpoints stay at 25 Hz. Joint feedback
and contact impulses update on every physics step. Changing frequency
requires a new collection directory.

`verify` reproduces held-out actions from the checkpoint and a fresh camera
frame, checks all state and sensor channels, then runs the same commands
with two or four times as many physics steps. It writes
`evaluation/refinement-2x.json` or `evaluation/refinement-4x.json`. Check
position, rotation and pad load differences even when task results agree.
For the two-package run above all 80 verdicts agreed at 500 and 1000 Hz,
with a maximum position difference of 0.38 mm. A separate single-package
run (seed 9600, rigid pads, eight training and four test layouts, 128 px)
had a 40.1 mm difference in a failed baseline placement at 500 versus
2000 Hz. Running the same seed with compliant pads reduced this difference
to 3.9 mm. All 24 action sequences and first images matched across the
following runs. Each cell shows the largest package position difference
over time and across 12 trials per controller.

| Contact model | Physics rates (Hz) | Image-blind mean | RGB policy |
| --- | ---: | ---: | ---: |
| Rigid | 500 and 2000 | 40.09 mm | 0.61 mm |
| Rigid | 1000 and 2000 | 33.84 mm | 0.26 mm |
| Compliant | 500 and 2000 | 3.88 mm | 0.52 mm |

All verdicts matched within each row. Peak changes in the RGB policy's
40 ms mean finger loads increased from 0.62 N to 1.93 N with compliance
at 500 versus 2000 Hz. These checks quantify numerical sensitivity within
RoboPhysics. A smaller position difference does not establish physical
accuracy or justify using the predicted forces as hardware labels.

### Native camera

```python
from robophysics.panda import Panda
from robophysics.panda_camera import PandaCamera

env = Panda()
obs = env.reset(xy=(0.31, 0.0))
sensor = PandaCamera(env, size=256)
sensor.configure({"blue": (0.29, 0.1), "orange": (0.33, -0.1)})
rgb, depth, instance = sensor.capture(obs)
```

Configure geometry after each reset. Joint and payload poses come from
the supplied observation. The procedural robot surfaces approximate the
link shapes. Shading and projected table shadows affect RGB only.
`robophysics.camera.Pinhole` also accepts indexed world-space triangles,
per-face colors and instance IDs. Pixel centers have integer coordinates.
Depth is optical-axis distance in metres. Zero denotes background for depth
and IDs. Use `sensor.camera.unproject` on (x, y, depth) triples to recover
world coordinates. With `samples=3` RGB averages nine rays, while depth and
labels retain the center ray.

With `sensor.configure(targets, virtual_targets=True)`, goal squares are
RGB overlays. This is the mode used for room transfers. Depth and
instance IDs still describe the surfaces behind them. To check a proposed
placement, pass axial depth, bottom-face center and horizontal half extents
to `sensor.camera.check_support(depth, (0.31, 0.1, 0.36), (0.016, 0.022))`.
The camera projects the footprint and checks the observed heights against
a 3 mm tolerance. A lower surface, occlusion or missing depth can rule out
a proposal. A clear result cannot detect subpixel gaps, establish material
strength or guarantee stability after release.

## Install and check

```sh
python -m pip install -e '.[fast]'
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
from robophysics.arm import rollout
from robophysics.panda import Panda

arm = Panda().arm
# q and v have shape (batch, joints), tau has shape (batch, steps, joints).
states = rollout(arm, q, v, tau, dt=0.001, refresh=1)
positions = states[:, :, 0]
velocities = states[:, :, 1]
```

For supported local XML files, use `Articulation.from_mjcf(path).arm`
from `robophysics.articulation`. Free-space rollout excludes dry friction
and returns every post-step state. The Panda environment applies joint
constraints and dry friction in its contact solver.

### Import a robot from URDF

```python
import numpy as np
from robophysics.urdf import load_urdf

robot = load_urdf("robot.urdf", approximate=True)
q = np.clip(np.zeros_like(robot.effort), *robot.limits.T)
v = np.zeros_like(q)
q, v, hits = robot.step(q, v, np.zeros_like(q), 0.001)
```

The reader fixes the root link at the origin and walks the tree in
parent-first order. Use `joint_names` for input order and `body_names`
for link indices. Fixed, revolute, continuous and prismatic joints are
supported. Moving links require mass and inertia. The reader rotates
the full inertia tensor into each link frame. The step checks commanded
effort, applies damping and dry friction, and solves joint speed and
position bounds alongside collisions. Supply `bodies=` and `scene=` to
interact with dynamic payloads and fixed geometry.

The default reads collision spheres. With `approximate=True`, boxes and
cylinders use enclosing chains of spheres. These can trigger early
contacts. If collision primitives are absent, the probe list is empty.
Select `geometry="visual"` explicitly to derive proxies from visual
primitives or `geometry="none"` to skip geometry. The reader rejects
mesh collision geometry, mimic joints, floating bases and closed chains.
Continuous joints have unbounded angles and require speed and effort limits.

### Batched joint motion

Use `joint_rollout` to screen many free-space command sequences with joint
limits and dry friction. URDF models also check effort and speed bounds.
The solver computes inverse mass columns when a joint needs a correction.
If simultaneous stops leave a residual, it solves the active bounds
together in the mass metric.

```python
from robophysics.joint_batch import joint_rollout

# q0 and v0 are [batch, joint]. Efforts are [batch, step, joint].
states = joint_rollout(robot, q0, v0, efforts, 0.001, refresh=1)
```

The output has shape `[batch, step, 2, joint]` for positions and velocities.
Collision and material interaction are excluded. Recheck selected actions
with `robot.step` and the actual scene. Larger `refresh` values reuse the
mass factorization, gravity and velocity bias over several steps. Commands,
joint damping and joint constraints update every step. Measure approximation
error on the robot and speed range of interest before choosing a value.

```sh
OPENBLAS_NUM_THREADS=1 NUMBA_NUM_THREADS=4 python -m benchmarks.joints path/to/robot.urdf
```

This times five warm batches of 128 trajectories with 128 steps each.
The benchmark checks one trajectory against individual steps and checks
all joint bounds. It reports errors relative to refreshing every step.

### Accuracy and throughput

Optional external comparisons have their own dependencies. To compare saved
controls in a separate MuJoCo environment, run
`uv run --script scripts/panda_reference.py runs/choice`. It writes
`evaluation/reference.json`. See [previous cross-solver results](docs/previous-comparisons.md)
for measured differences and a contact sensitivity analysis.
The standalone arm and Panda comparison
benchmarks below require MuJoCo and local XML assets. They can be run
from a separate environment with `pip install -e '.[fast]' mujoco==3.3.7 robosuite==1.5.2`.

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

### Panda torque measurements

Compare the static model with the [Neural Actuation Dataset](https://huggingface.co/datasets/frankzydou/NAD/blob/main/README.md)
using the `fast` extra. The first command uses the Hugging Face CLI to fetch
only the 35 Franka lift-and-hold recordings. The evaluator checks their hashes.

```sh
hf download frankzydou/NAD --repo-type dataset --revision 88838bce278e381a830a71af83e27dfbb1dac414 --include 'data/franka/lift_hold/*/*.csv' --local-dir build/nad
python -m benchmarks.panda_telemetry build/nad/data/franka/lift_hold
```

Select nine-sample windows with joint 2 below −0.25 rad and every joint
speed below 0.02 rad/s. At each center pose, predict gravity torque with
symmetric fingers and a point payload at the tool center. Compare with
measured link torques. The payload comes from the nominal weight label.
Average absolute error equally across joints and recordings.

| Recordings | Default (N·m) | Fitted masses (N·m) | Constant correction per joint (N·m) |
| --- | ---: | ---: | ---: |
| Five published tests | 1.204 | 0.394 | 0.139 |
| All seven 600 g trials | 1.239 | 0.414 | 0.129 |

Both fits used only the 24 training trials with 200–500 g payloads. The
two evaluation rows share one recording. Two of four effective mass factors
reached the 1.25 upper bound. A constant torque correction performed best
over these similar holds. The data cannot distinguish a sensor bias from a
model error across this limited pose range. Neither fit changes the engine
defaults. This check covers static loading only. Motion, grasp forces and
closed-loop policy transfer require separate measurements.

## Rigid manipulation

`robophysics.rigid.step` advances the robot and one freely translating and
rotating box, sphere or compound solid. Robot contact geometry consists of spheres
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
to cross a contact feature. For robot self-contact, supply
`link_pairs=LinkPairs(probes, [(i, j), ...])` from `robophysics.rigid`.
The two indices select spheres in the same probe sequence passed to
`step_scene`. Self-contact uses the relative point Jacobian of the two
links. The impulse acts on `Impact.sphere` and its opposite acts on
`Impact.other_sphere`. Exclude overlapping joint housings.
Pad contact with the table reports
`Impact.pad_table=True` separately from contacts with the payload.

Use `step_scene(arm, q, v, effort, dt, bodies, pads, floor=height)` from
`robophysics.rigid` for several moving objects. Supply distinct `Body`
instances in a stable order. Optional `forces` and `torques` have shape
`(len(bodies), 3)` in world coordinates. The solver applies a shared set
of constraints so a push can move a neighbor and a stack can transmit load
to the table. When `hit.body` is present, its impulse acts on
`bodies[hit.body]`. For a pair, `bodies[hit.other]` receives the opposite
impulse at the same point. Both indices can be zero, so check against `None`.

After applied torques and contact impulses, free boxes use an implicit
midpoint rotation in body coordinates. The corresponding Cayley rotation
keeps the world angular momentum fixed during this part of the step.
Large rotations are subdivided internally. Contacts are still evaluated
once per physics step. Spheres use constant angular velocity during free
rotation. Use `rotation_method="frozen"` on `Body` or the primary payload
of `Panda` to reproduce the older constant-angular-velocity box update.

`python -m benchmarks.rotation` measures four seconds of torque-free
tumbling. A 250 g box with half extents (10, 30, 40) mm and initial angular
velocity (6, 13, −10) rad/s gained 25.8% rotational energy at 500 Hz with
the older method. Midpoint peak relative energy error was 2.0e-15 at
500 Hz. The symmetric-top regression checks second-order convergence
against analytical precession. These tests isolate free motion. Impacts
and friction can dissipate energy.

Sweep and prune bounds candidate pairs using translation and rotation.
The narrow phase uses sphere distances or oriented box separating axes
with clipped faces and edge contacts. When the entire incident box
projects inside a supporting face with sufficient margin for the
penetration and motion, a direct face test skips the other axes and
polygon clipping. Overhangs use the general solver. Contacts use the current geometry
and predicted normal motion. Fast grazing impacts can still be missed.
Check timestep and solver iteration convergence for the intended load.

To measure full-arm throughput with the recorded trajectory from the
room setup above, run this command from the source checkout.

```sh
OPENBLAS_NUM_THREADS=1 python -m benchmarks.panda_contact runs/links/episodes/layout-9900-red-blue.npz
```

The warmup checks the recorded states, contact loads and efforts for
exact agreement. Timing includes feedback control, link collisions,
two moving packages and 24 solver iterations. It excludes rendering,
loading, reset and compilation. On an i9-12900K with Numba, the median
of five 1,840-step runs increased from 961 steps/s at revision
`547c372` to 1,360 steps/s with the direct face test and compiled
validation and angular contact calculations. At 500 Hz this is 2.72
simulated seconds per second for this trajectory.

### Moving convex and compound solids

Use a collision OBJ with one closed convex shell per piece. Give each
piece its own vertex indices. Several pieces can form a concave object
with an open interior or handle. The loader checks the edge connectivity
and convexity of each component and integrates uniform density over
tetrahedra to compute the center of mass and principal moments.

```python
from robophysics.mesh import TriangleMesh
from robophysics.panda import Panda
from robophysics.rigid import Body
from robophysics.solid import Solid

cup = Solid(TriangleMesh.from_obj("porcelain_mug_col.obj"))
free = Body(0.24, cup.center, solid=cup)  # original OBJ coordinates
env = Panda()
obs = env.reset(solid=cup, xy=(0.32, 0.0), mass=0.24)
```

`Body.position` is the center of mass. The initial rotation maps principal
axes to the OBJ frame. Use `body.rotation @ cup.axes.T` for the rotation
relative to the asset. Reset places the lowest vertex on the table.
The camera renders the collision triangles. Free bodies, fixed surfaces,
joint fixtures and robot probes can contact the pieces independently.
Translational sweeps use face and edge separating axes for polyhedra
and sphere sweeps against component triangles for probes.

Overlapping pieces contribute additively to mass moments. Rapid rotation
uses angular padding with predictive contacts and can miss a collision.
Refine the timestep for thin features. The CPU rigid and liquid solvers support
these solids. The CUDA rigid solver still requires primitives.

### Passive drawers and doors

`robophysics.fixture.Fixture` binds a group of boxes and spheres to a
slide axis. Supply a world pivot for a hinge. Specify each part at joint
position zero, including its mass in kg. The assembly computes the center
of mass and joint inertia. Overlapping primitives contribute additively.

```python
from robophysics.fixture import Fixture
from robophysics.scene import Fixed
from robophysics.rigid import step_bodies

drawer = Fixture(parts, masses, axis=[1, 0, 0], limits=[0, 0.16], damping=50)
door = Fixture(panels, panel_masses, axis=[0, 0, 1], limits=[0, 1.5],
               pivot=[0.6, 0.1, 0.4], frictionloss=0.1)
hits = step_bodies(payloads, 0.001, fixtures=[drawer, door])
```

The solver updates `q` and `v` with joint stops, gravity, viscous damping,
dry friction and contact impulses from free bodies and robot probes.
`effort` applies a persistent force or torque, initially zero.
`Impact.fixture` identifies the moving fixture. Place fixtures so that
their permitted travel clears fixed geometry and other fixtures. The
solver omits fixture-to-fixture, fixture-to-scene and fixture-to-liquid
contact. A fixture has one independent joint.

`Panda(fixtures=[drawer])` copies the starting fixture state on reset.
Use `env.fixtures` for live access. Camera IDs start at 200. State
snapshots include the fixtures, and observations include their positions,
speeds and applied efforts.

`robophysics.fixture_xml.load_fixture(path, joint_name, origin=(x,y,z), yaw=angle)`
reads a named joint from a local XML file. It applies fixed ancestor
transforms and reads local collision boxes or spheres, joint limits,
damping and friction. Use explicit diagonal inertia or masses or densities
on the primitives. Angles are in radians. This imports only the moving
part. Surrounding cabinet walls and neighboring drawers are separate
geometry. Use `sensor.configure(None)` for a scene without goal markers.

### Gear trains, belts and racks

Pass `gears` to `step_bodies`, `step_scene` or `step`. Each ideal gear
couples two fixture indices by `q_driven = ratio * q_driver + offset`.
Use a negative ratio for reversing gears and metres per radian for
a rack. Start all joints in phase. Inconsistent speeds are projected
inelastically onto the shared motion at engagement.

```python
from robophysics.fixture import Fixture, Gear
from robophysics.rigid import step_bodies
from robophysics.scene import Fixed

def shaft(x):
    return Fixture([Fixed([x, 0, 0], radius=0.04)], [0.3],
                   [0, 0, 1], [-20, 20], pivot=[x, 0, 0])

motor, pinion = shaft(0), shaft(0.1)
rack = Fixture([Fixed([0, 0.08, 0], half_extents=[0.2, 0.01, 0.02])],
               [0.6], [1, 0, 0], [0, 0.1], damping=4)
motor.effort = 0.01
train = [Gear(0, 1, -0.5), Gear(1, 2, -0.02)]
for _ in range(100):
    step_bodies([], 0.001, fixtures=[motor, pinion, rack], gears=train)
```

Applied efforts, damping, gravity, dry friction, travel stops and payload
or arm contact act through the reflected inertia of the entire train.
The axes are fixed in world space. Tooth contact, backlash, belt slip
and transmission losses beyond joint friction and damping are omitted.

### Fixed geometry and range sensing

Use `TriangleMesh(vertices, faces)` for indexed two-sided surfaces in
world metres, including concave interiors and open shells. The OBJ reader
accepts triangles and convex polygons and ignores visual materials.

```python
from robophysics.mesh import TriangleMesh
from robophysics.scene import StaticScene

cup = TriangleMesh.from_obj("cup.obj", scale=1.0)
scene = StaticScene([cup])
hit = scene.sweep_sphere([0, 0, 0.2], 0.008, [0, 0, -0.25])
```

The sphere sweep returns the first fraction along the displacement,
shape index and surface normal, or `None` for a miss. It tests mesh
faces, edges and vertices. The rigid solver uses these sweeps for robot
probes and free spheres, and swept separating axes for translating boxes.
Rays, contact and Panda camera triangles use the same world coordinates.
`StaticScene` meshes stay fixed. The solver uses predictive impulses at the
current pose. Rotating boxes use angular padding and still require small
timesteps. Avoid initializing objects inside closed surfaces.

Pass a `StaticScene` as `scene=` to `step`, `step_scene`, `step_bodies` or
`Panda`. The engine builds a bounding volume hierarchy once. Collision
queries use swept bounds, followed by sphere or oriented box contacts.
Fixtures contribute constraints without adding degrees of freedom.
`Impact.fixed` indexes the fixture. For a robot touching a fixture,
`Impact.body` is `None`. Fixed and moving shapes share the same friction law.

```python
from robophysics.scene import Fixed, StaticScene
from robophysics.panda import Panda

room = StaticScene([
    Fixed([0.35, 0, 0.34], half_extents=[0.25, 0.32, 0.02], name="bench"),
    Fixed([0.58, 0, 0.48], half_extents=[0.01, 0.32, 0.12], name="backstop"),
])
env = Panda(scene=room, ground_plane=False)
ranges, ids = room.raycast([0.3, 0, 0.8], [[0, 0, -1], [0, 0, 1]])
```

With `ground_plane=False`, `floor` sets the initial package support height.
A body can fall past the edge. The camera caches fixed surfaces and assigns
IDs from 1000 in fixture order. Rays query fixed geometry only. Misses return
infinite range and index -1. Direction magnitude does not change the range.

`robophysics.room.load_room(path, origin=..., yaw=...)` reads RoboScenario
numeric room snapshots (`native.npz`) using NumPy. The origin and yaw
(radians) locate the robot base in the room. Movable subtrees are excluded
unless `freeze=True` holds them at their recorded poses. Use
`approximate=True` to allow local bounding boxes for meshes, cylinders,
capsules and ellipsoids. Inspect `geometry_ids`, `movable` and `approximated`
for source indices. Approximations can close openings in concave geometry.
Use `result.scene` for collision. No simulator is loaded.

Pass `triangles=True` to read indexed mesh faces from the snapshot.
The importer checks local face indices, applies the source pose and base
transform, and reports zero-area faces removed in `discarded_faces`.
For both `room` and `benchmarks.room`, use `--triangles` to activate
this path. Keep `--approximate` on the room command when the input also
contains capsules, cylinders or ellipsoids. Replay with the same flags.
On a living-room snapshot this retained 28,098 triangles across 482
fixtures and reduced the number of bounding boxes used as approximations
from 488 to six. The fixed room still excludes movable subtrees.

`python -m benchmarks.mesh path/to/mug.obj` checks an upright vessel
with its opening over the z axis. It compares the time of the first
contact to a sphere sweep and measures mean support over the last
250 ms of a one-second drop at two timesteps. Pass multiple OBJ files
to check the same conditions across assets.

```sh
python -m benchmarks.room path/to/room/native.npz
python -m benchmarks.room --freeze path/to/room/native.npz
```

The benchmark compares ray distances to resting height and normal force
on isolated horizontal surfaces. It reports each sampled face, the number
of approximations and warmed ray throughput. Repeated snapshots can share
surfaces. This checks consistency within the engine.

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

To model a finite contact area, pass a per-probe disk radius in metres,
for example `PadCompliance(40000, 20, patch_radius=0.002)`. The default
radius is zero, preserving point contacts. For uniform pressure the
mean moment arm is two thirds of the disk radius. The solver projects
sliding impulse and spin impulse divided by that moment arm onto one
Coulomb ball. The robot and payload receive opposite moments.
`Impact.spin_impulse` is the signed angular impulse about the contact
normal in N m s. This assumes a fixed circular patch and an ellipsoidal
friction limit. Radius and compliance need independent measurements.
Larger radii can overestimate the resistance of a lightly loaded pad.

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
By default only the pads collide. Use `Panda(link_collisions=True)` to add
collision spheres along the arm, wrist, palm and finger shanks. Nonadjacent
segments at least three groups apart also collide with one another. These
proxies approximate the link housings. They cannot certify mesh clearance.
Upper links near the base ignore the infinite tabletop plane. All links
interact with finite fixtures. For a raised bench use a `StaticScene`
with `ground_plane=False`.

In this mode `obs["link_loads"]` gives per-link mean normal loads in N
against payloads, fixtures, the infinite plane and other robot links,
in that order. A self contact contributes to both links. These are sums
of load magnitudes, not vector resultants. Only the six fingertip probes
use the optional compliant contact law.

The experiment launcher accepts `--link-collisions` on `run` and `collect`.
This uses a finite 50 × 64 cm bench, records the load channels, and checks
unintended arm contacts during scoring. Combine with `--finite-pads` for
compliant fingers with 2 mm friction patches. Use a new directory when
changing collision settings.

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

## Volumetric elastic solids

`robophysics.elastic.SoftBody` integrates linear tetrahedral elements with
finite-strain stress, lumped mass and symplectic Euler. Supply a rest mesh
as `SoftBody(vertices, tetrahedra, material)` or generate a rectangular block.
`Elastic(density, shear, bulk)` uses a compressible neo-Hookean law. Set a
finite `limit` for Gent stiffening. `Elastic.blatz_ko(density, shear)` uses
the [Blatz–Ko foam law](https://www.sandia.gov/files/sierra/SM_LAME_5_30/main/models/hyperfoam.html)
with small-strain Poisson ratio 0.25. Use kg/m³ and Pa.

```python
from robophysics.elastic import Elastic, SoftBody

pad = SoftBody.block([0.08, 0.04, 0.02], [8, 4, 2], Elastic.blatz_ko(120, 30000))
pad.pinned[:] = pad.rest[:, 2] == 0
dt = 0.5 * pad.max_dt
for _ in range(100):
    reaction = pad.step(dt)
print(pad.energy(), reaction[pad.pinned].sum(axis=0) / dt)
```

Set `targets` for prescribed pin motion. Optional `forces` in newtons act
per vertex. A horizontal `floor` supports unilateral contact with Coulomb
friction. Pins override floor response. The returned impulses are in N s.
`max_dt` estimates a step from rest altitudes and wave speed. Refine it
under strong compression or stiffening. Inverted elements or a violated
Gent limit reject the step. Very high bulk moduli can cause locking.
The solver omits plastic crushing, fracture, self-contact and general
two-way rigid contact.

### Measured rubber stress

The optional benchmark reads the pinned [Anssari-Benam and Bucchi PDF,
Table A.1](https://pure.port.ac.uk/ws/portalfiles/portal/23273256/Anssari_Benam_Bucchi_2020_AAM.pdf#page=33)
using PyMuPDF. It fits 25 uniaxial measurements from Treloar's rubber
tests and reserves both other deformation modes. The calculation uses
incompressible stretches and eliminates the pressure via the traction-free
direction. It measures the material law only. Density, bulk modulus,
dynamic response and foam behavior are outside this comparison.

```sh
python -m pip install pymupdf
mkdir -p build
curl -LfS https://pure.port.ac.uk/ws/portalfiles/portal/23273256/Anssari_Benam_Bucchi_2020_AAM.pdf -o build/treloar-source.pdf
python -m benchmarks.rubber build/treloar-source.pdf
```

| Cauchy stress RMSE in MPa | Uniaxial fit | Biaxial (17) | Planar (14) |
| --- | ---: | ---: | ---: |
| Neo-Hookean, shear 615,479 Pa | 4.659 | 1.261 | 3.203 |
| Gent, shear 242,856 Pa, limit 78.516 | 0.424 | 0.890 | 0.367 |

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
python -m benchmarks.contact --body right_hand --n 24 --duration .2 --iterations 12 48 96
python -m benchmarks.contact --body right_hand --n 24 --duration .2 --iterations 12 48 --warm-start 1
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

### Batched rigid contact on CUDA

Install the CUDA extra for `robophysics.cuda_rigid.CudaBoxes`. Each world
has one free oriented box, a horizontal plane and optional prescribed
spherical probes. A Triton kernel solves frictional contact in the body
frame. Rotation uses the midpoint method with a fixed iteration budget.

```python
from robophysics.cuda_rigid import CudaBoxes

batch = CudaBoxes([0.12] * 8192, [0.016, 0.020, 0.025], radii=[0.004])
batch.position[:, 2] = 0.025
batch.probes[:, 0, 1] = -0.024
batch.probes[:, 0, 2] = 0.025
batch.probes[:, 0, 4] = 0.06
batch.capture()
for _ in range(100):
    batch.step(check=False)
    batch.probes[:, :, :3].add_(batch.probes[:, :, 3:], alpha=batch.dt)
assert not batch.invalid.any()
```

Inputs are world-space SI values. Probe rows contain xyz position then
linear velocity. Update existing tensors in place, including `force`
and `torque`. CUDA graph capture retains buffer addresses and scalar
settings. Impulses on the box use the eight corners first, then the probes.
Worlds with nonfinite results, invalid frames or an angular step bound
above 0.125 freeze. Check `invalid` before using results, restore that
world's state, correct the inputs and clear its flag before resuming.

`python -m benchmarks.cuda_boxes` drives boxes of 90–180 g along a
plane with six prescribed probes and 24 iterations. An RTX A6000 ran
32,768 worlds for 256 steps at 12.57 million world steps/s in float32.
All worlds had floor and probe contact. Maximum vertical impulse balance
error was 1.43e-6 relative to integrated weight. Timing includes probe
motion and impulse accumulation after graph capture. The probes receive
no dynamic feedback. This measures isolated payloads and excludes
articulated dynamics, rendering and transfers to the host.

### Independent CUDA worlds for spheres, elastic solids and liquids

Install `.[fast,cuda]` and initialize a CPU template. Each CUDA batch
copies its template and adds a leading world dimension to the state.
Vary forces, poses or initial speeds by updating individual rows.

```python
from robophysics.cuda_elastic import CudaElastic
from robophysics.elastic import Elastic, SoftBody

pad = SoftBody.block([0.08, 0.04, 0.02], [8, 4, 2], Elastic.blatz_ko(120, 30000))
pad.pinned[:] = pad.rest[:, 0] == 0
batch = CudaElastic(pad, worlds=512, dt=0.5 * pad.max_dt)
batch.capture()
batch.forces[0, -1, 2] = -0.01
for _ in range(100):
    batch.step(check=False)
assert not batch.invalid.any()
print(batch.x[0, -1].cpu())
```

- `CudaSpheres(bodies, worlds, dt, floor=0)` in `robophysics.cuda_spheres`
  accepts spherical `Body` instances. A Triton solver handles pair impulses,
  friction, spin and floor collisions. Each row of `impulse` covers floor
  contacts in body order, then pairs in lexicographic order acting on the
  higher index. Set `force` and `torque` in world coordinates. Pair storage
  scales quadratically. Use small groups and refine fast impacts.
- `CudaElastic` shares the CPU tetrahedral laws, pin targets, nodal
  `forces`, floor friction and reaction impulses. Connectivity and material
  are common to all worlds.
- `CudaLiquid(water, worlds, dt)` in `robophysics.cuda_liquid` takes a
  `Liquid` template. Triton transfers particles to and from dense grids.
  It includes tank walls, pressure, viscosity, optional tension and bed
  drag. State tensors are `x`, `v`, `gradient` and `ratio`.

These batches advance separately. Use the CPU solvers for joint mechanisms
and liquid interactions with other bodies. Update tensor contents in place.
`capture()` records the fixed step on a CUDA graph without advancing.
`step()` raises after freezing an invalid world while valid worlds continue.
With `check=False`, inspect `invalid` before consuming outputs. Restore the
affected rows and clear their flags before resuming. Floating-point atomic
sums can vary in their last bits.

```sh
OPENBLAS_NUM_THREADS=1 python -m benchmarks.cuda_materials
OPENBLAS_NUM_THREADS=1 python -m benchmarks.cuda_materials --precision float64
```

One float32 run on an RTX A6000 used PyTorch 2.7.1 and Triton 3.3.1.
Timing covers 100 steps after capture and one warm-up step. Rates sum
over all worlds. The last column compares every world's final positions
with a matching CPU rollout. All worlds finished.

| World contents | Worlds | World steps/s | Max coordinate difference (m) |
| --- | ---: | ---: | ---: |
| Three stacked spheres, 32 iterations | 8,192 | 16,860,872 | 2.15e-8 |
| Cantilever with 384 foam tetrahedra | 512 | 128,774 | 3.58e-8 |
| Collapsing column with 1,024 particles | 64 | 104,055 | 6.86e-8 |

The throughput numbers exclude rendering, transfers to the host and
compilation. CPU agreement checks implementation consistency on short
trajectories. It does not establish accuracy against real materials.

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
By default the stress uses compression-only pressure, an artificial sound speed and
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
joint stops and dry friction are applied afterward.

Use `sheet.step(dt, liquid=water, tank_origin=origin)` to exchange
impulses between a flexible surface and the liquid grid. The same options
on `robophysics.contact.step` include robot contact in the update.
Interior nodes near the sheet project onto the nearest covering triangle.
Barycentric weights distribute the normal impulse among its vertices.
`sheet.liquid_impulses` records N s per vertex, including loads on pins.
The method uses one pass before sheet strain and bending constraints.
Keep the sheet away from tank walls. It can leak through unresolved folds
or edges. Ambient flow and particle liquid are separate choices.

`python -m benchmarks.wet_sheet` compares a 64 g liquid block hitting an
80 mm square membrane. At eight sheet elements per side, center lift after
20 ms was 7.35, 9.10 and 8.34 mm at four, eight and twelve liquid cells
per block width. Across six grid combinations the peak momentum error
was below 7e-14 N s. Lift remains sensitive to resolution. This is a
conservation and refinement check without measured membrane loads.

Pass `liquid=water, tank_origin=origin` to `rigid.step` or
`rigid.step_scene` to include free spheres, oriented boxes and compound
solids alongside the robot. A single call advances all three systems. The origin locates
the tank's lower corner in world coordinates. Use the liquid timestep
limit, including the rim speed of rotating bodies. Grid nodes inside each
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

For a mesh payload, the grid tests the convex pieces separately in the
body frame. Each node uses the closest face of the deepest containing
piece. This approximates the outward normal near overlapping pieces.
By default the solver expands the component bounds and face planes
by half a cell for liquid contact. Narrow gaps can close and thin walls
can still leak. Use `Liquid(..., mesh_margin=0.0)` to sample the original
mesh, or set a margin in metres. Dry contacts and inertia are unchanged.

The following test uses a local LIBERO collision asset. It drops 8 g
of water into a 240 g porcelain mug on a table. It records the fraction
of particles that ever pass below the base plane, volume drift and the
mean table force during the last 40 ms. It reports failed runs and
returns a nonzero exit status if any numerical guard trips.

```sh
python -m benchmarks.wet_mug path/to/porcelain_mug_col.obj
```

Five of six runs reached 160 ms with the default margin. No particles
passed below the base plane in those runs. Mean table force ranged from
2.418 to 2.433 N against a combined weight of 2.433 N. Peak volume drift
was large (13.6–28.0%). At 2.5 mm spacing and 31.25 µs per step the
volume guard stopped the run at 128.875 ms. At 5 mm and 125 µs with
`--margin 0`, 26% of particles ended below the base. These results
demonstrate load transfer. Fluid retention and volume accuracy during
longer manipulation are still open.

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

With Numba on an i9-12900K, the 8,192-particle column took 1.43 s
for 120 ms of simulated time (5.02 million particle steps/s), down
from 2.54 s at revision `819facc`. The 1,024-particle case took
0.098 s. Timing excludes compilation. The kernels reuse parts of the
affine momentum transfer across grid nodes and accumulate the velocity
gradient locally. A separate 250-step comparison at 130 µs with 8,192
particles reproduced all four particle state arrays exactly. Timings
exclude rigid contacts, flexible surfaces and rendering.

### Optional cohesion during expansion

Set `Liquid(..., tensile_limit=100.0)` to allow pressure down to −100 Pa.
The pressure law is `max(density * sound_speed**2 * (1/J - 1), -tensile_limit)`
where `J` is the local volume ratio. The default is zero. The optional
negative pressure resists expansion and can affect breakup or cause
clumping. It leaves compressive pressure unchanged. Treat the limit as
an experimental numerical setting. It has no calibration as a material
property and does not model surface tension.

Add `--tensile-limit 100` to the liquid, impact, wet_mug or column benchmark
commands to reproduce these comparisons. The value was chosen after
testing several limits on the coarse vessel case.

| Test | Default peak volume drift | Peak drift with 100 Pa limit |
| --- | ---: | ---: |
| Vessel drop, six grid and timestep combinations | 13.6–28.0% in five runs, one stopped | 0.76–1.36% in all six |
| Box entry, eight cells per width, 125 µs | 7.24% | 3.59% |
| Free column, 8,192 particles, 120 ms | 0.21% | 0.31% |

The vessel runs with the limit enabled all reached 160 ms without a
particle crossing below the base plane. Mean table forces ranged from
2.420 to 2.433 N. On the two measured columns below with zero bed drag,
the change in relative front error was under 0.12 percentage points at
each resolution. Lower volume drift alone gives little evidence for
better front prediction.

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
