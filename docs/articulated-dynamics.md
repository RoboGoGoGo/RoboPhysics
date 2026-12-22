# Articulated dynamics

Run the benchmark commands from a [source checkout](../CONTRIBUTING.md#local-setup).

The solver handles fixed-base trees of rigid links, welded bodies, revolute
and prismatic joints. It projects link inertia, gravity and velocity-dependent forces into
joint space, solves for acceleration and integrates with semi-implicit Euler.
It takes joint torques directly. Contacts, joint limits, actuator dynamics,
and constraints between branches are excluded.

```python
import numpy as np
from robophysics.arm import rollout
from robophysics.panda import Panda

arm = Panda().arm
q = np.zeros((2, len(arm.armature)))
v = np.zeros_like(q)
tau = np.zeros((2, 20, q.shape[1]))
tau[1, :, 0] = 1.0  # Apply 1 N m to the first joint of the second arm.
states = rollout(arm, q, v, tau, dt=0.001, refresh=1)
positions = states[:, :, 0]
velocities = states[:, :, 1]
```

For supported local XML files, use `Articulation.from_mjcf(path).arm`
from `robophysics.articulation`. Free-space rollout excludes dry friction
and returns every post-step state. The Panda environment applies joint
constraints and dry friction in its contact solver.

## Import a robot from URDF

Run this from the repository root to load the [two-link example](../benchmarks/validation/two_link.urdf).
Pass a path to your own URDF to change the robot.

```python
import numpy as np
from robophysics.urdf import load_urdf

robot = load_urdf("benchmarks/validation/two_link.urdf", approximate=True)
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
For each `robot.spheres[i]`, `robot.sphere_names[i]` gives the source
geometry name or `None`. All spheres derived from a single shape share
its name. Pair it with `robot.body_names[robot.spheres[i].body]` to find
the link, for example when labeling contacts or assigning pad friction.
Select `geometry="visual"` explicitly to derive proxies from visual
primitives or `geometry="none"` to skip geometry. The reader rejects
mesh collision geometry and cycles in the URDF tree.
Continuous joints have unbounded angles and require speed and effort limits.

## Batched joint motion

Use `joint_rollout` to screen many free-space command sequences with joint
limits and dry friction. URDF models also check effort and speed bounds.
The solver computes inverse mass columns when a joint needs a correction.
If simultaneous stops leave a residual, it solves the active bounds
together in the mass metric.

```python
import numpy as np
from robophysics.joint_batch import joint_rollout
from robophysics.urdf import load_urdf

robot = load_urdf("benchmarks/validation/two_link.urdf")
q0 = np.zeros((2, len(robot.effort)))
v0 = np.zeros_like(q0)
efforts = np.zeros((2, 20, q0.shape[1]))
efforts[1, :, 0] = 1.0
states = joint_rollout(robot, q0, v0, efforts, 0.001, refresh=1)
```

The output has shape `[batch, step, 2, joint]` for positions and velocities.
Collision and material interaction are excluded. Recheck selected actions
with `robot.step` and the actual scene. Larger `refresh` values reuse the
mass factorization, gravity and velocity bias over several steps. Commands,
joint damping and joint constraints update every step. Measure approximation
error on the robot and speed range of interest before choosing a value.

```sh
OPENBLAS_NUM_THREADS=1 NUMBA_NUM_THREADS=4 python -m benchmarks.joints benchmarks/validation/two_link.urdf
```

This times five warm batches of 128 trajectories with 128 steps each.
The benchmark checks one trajectory against individual steps and checks
all joint bounds. It reports errors relative to refreshing every step.

## Accuracy and throughput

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

## Panda torque measurements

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

[Documentation index](README.md) · [RoboPhysics quickstart](../README.md#install-and-run)

## Oriented link boxes

Use `load_urdf(path, exact_boxes=True)` for one rigid `LinkBox` per box,
including its local orientation. Add `approximate=True` for cylinders.
The default import behavior stays unchanged. For manual models include
`LinkBox(body, center, half, rotation)` from `robophysics.contact` in the
same probe sequence as spheres. Here `half` is the vector of half extents.
Box contacts use the robot point Jacobian at each contact, so an off-center
hit can turn a joint. For sheet, liquid and elastic coupling use spheres.

## Transmissions, closures and moving bases

`load_urdf` imports linear `mimic` relations. The follower keeps its mass
and joint coordinate. Its effort rating still applies. Set the follower's
effort to zero for a passive follower. For a nonzero offset, provide an
initial `q` satisfying the relation. Use `WorldBatch` for coupled rollouts.

Pass a sequence of `constraints` to `World` or `rigid.step_scene`. The
classes below are in `robophysics.mechanisms`.

- `JointCoupling(driver, follower, ratio, offset)` uses zero-based joint
  indices and enforces `q[follower] = ratio * q[driver] + offset`. Negative
  ratios suit opposing fingers. Initialize both position and velocity in phase.
- `PointClosure(first, second, a, b)` keeps two link-local points together
  with a ball joint. Use body indices, with body zero for the world. Start
  with coincident anchors. Each tick corrects a fraction of position error
  (default 0.2) through the velocity solve. This is a linearized constraint
  and can drift at large timesteps. The solver reports unresolved velocity
  constraints instead of committing an inconsistent step.

Use `world.apply_impulse(link, point, impulse)` between ticks to disturb a
coupled mechanism. The point is local to the link and the impulse is in
world axes in N s. The call changes velocity while preserving the current
joint positions and clock. It distributes the impulse through the coupled
inertia and rejects a speed limit violation without changing the state.
Contact and travel stops react at the next physics step.

The [insertion test](../tests/test_mechanisms.py) drives a 10 mm square peg
through a 10.2 mm square opening by pushing the follower of a reversing
transmission. At 0.05 mm lateral offset the tip enters 5 mm in 12 ms.
At 0.15 mm offset it stops at the rim. This checks collision geometry and
the reaction on both stages with friction disabled.

For a mobile tree, call `load_urdf(path, base_speed=(5.0, 10.0))` with
linear and angular coordinate speed caps in m/s and rad/s. The root needs
positive mass and inertia. Six unactuated coordinates precede the URDF
joints in x, y, z, yaw, pitch, roll order. Contacts, gravity and internal
joint reactions move the base. Pitch is limited to ±1.56 rad to avoid
the Euler singularity by default.

For unrestricted rotation use `World(dt=..., **robot.world_options(free_root=True))`.
The orientation lives in `arm.base_rotation`, a body-to-world rotation matrix.
Initialize it through a checkpoint for a tilted start. Positions 3 through 5
in `arm.q` stay zero. Their velocities are body angular velocity in Z,Y,X
order. The solver recenters the local rotation coordinates every tick and
integrates the frame with the rotation exponential. Speed caps still apply.
Use this mode through World or WorldBatch, including their cameras.

`DistanceClosure(first, second, a, b, length=...)` joins local anchors with
a rigid rod. Use two distinct point closures on one axis to model a hinge.
At each step the solver projects both the free velocity and the inverse
mass matrix onto the allowed motion. Contact, joint friction and travel
stops therefore act through the inertia of the coupled mechanism. For
example, a slider driving a second slider at ratio −2 feels four times
the follower mass in addition to its own. If the follower reaches its
speed limit, the driver slows in the same solve. Each new closure uses
the directions left free by the preceding rows. This allows redundant
constraints and coupled loops.
Inconsistent equations still fail the residual check. Initialize the
mechanism in a feasible pose and avoid coincident rod endpoints.

## Robot interaction with deformable materials

Call `robot.step_material(q, v, effort, dt, material)` with a `SoftBody`,
`Sheet` or `Liquid`. Use independent joints and spherical probes. The
method applies the URDF ratings and joint bounds, updates the material in
place and returns joint positions, velocities and solver-specific contact
data. For sheets and elastic bodies the third output is a list of impacts
on the material. For liquids it is a per-probe array of impulses on the
robot. Use the timestep required by the material solver. See
[material dynamics](deformable-materials.md) and [liquids](fluids.md).
