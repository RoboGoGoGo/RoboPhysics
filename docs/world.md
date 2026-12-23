# World API

`World(machine, dt=..., bodies=..., arm=..., q=..., v=..., spheres=...)`
owns an independent copy of its inputs. Use a fresh `Machine` or leave
it out for a rigid-body or robot scene. Use a fixed timestep in seconds.
The four factories `make_door`, `make_dispenser`, `make_faucet` and
`make_heater` in `robophysics.functional_examples` return editable
machines. The first three use 0.002 s in the examples, the last uses 0.05 s.

For a fixed-base URDF, use `robot = load_urdf(path)` from `robophysics.urdf`
and `world = World(dt=0.002, **robot.world_options())`. This carries the
collision probes, dry friction, position, speed and effort limits into the
world. For a custom arm, supply optional `effort_limits` in joint order
(N for slides, N m for hinges). Zero means a passive joint. A command or
restored action beyond a rating raises `ValueError` before any lane changes.
The ratings are part of the model ID, so checkpoints made without ratings
need a world constructed with the original options.

## Actions and observations

Inspect `world.action_keys` and `world.observe()` before stepping. Components
are numbered by type in first-reference order, starting with fixtures and
bodies in the order given, then the parts and their connected components.
Arrays are detached copies. All controls persist until changed or reset.

| Key | Quantity |
| --- | --- |
| `fixture.0.effort` | Applied N or N m |
| `spring.0.rest` | Rest position in m or rad |
| `latch.0.locked`, `switch.0.closed` | Boolean lock or manual switch |
| `thermalmass.0.power` | External heater power in W |
| `tank.0.pressure` | Applied gauge pressure in Pa |
| `valve.0.opening` | Fraction from 0 through 1 |
| `arm.effort` | Joint forces or torques, read-only when using a joint drive |
| `arm.target_q`, `arm.target_v`, `arm.feedforward` | Drive position, velocity and extra effort commands |
| `forces`, `torques` | World-frame arrays of shape (body count, 3) |

`world.step(actions, steps=n)` advances n steps with the given controls and
returns observations. Omit actions to continue. A failed call restores its
starting state and controls. `world.time` is the integer tick count times
the timestep. `world.contacts` gives the final step's impact records.
`world.reset()` restores the original inputs and returns observations.
Automatic switches respond to sensors and have no manual control channel.

For a robot supply an `Arm`, optional initial joint vectors and the same
`Sphere`, `LinkBox` or `LinkMesh` probes used by `rigid.step_scene`. Observe `arm.q` and `arm.v`.
Rigid options include floor, floor friction, iterations and static scene.
Body-only worlds accept a gravity vector. Arm worlds use model gravity and
accept joint limits, friction loss, slip speed, compliant pads and link
pairs. For deformable meshes or particle flow, use the following options.

## Robots, deformable materials and liquid

A robot can push on a compliant pad that in turn displaces water. To
measure the impulse reaching the water, put the robot, pad and particles
in the same CPU `World`. Each physics step transfers momentum on one
shared grid. The solver then alternates material and rigid contact passes
using the same robot and body velocities. Motor commands, joint limits,
machine components and contacts all advance on the world clock.

In this example the slide starts with its probe touching the pad. We
turn off gravity and compare two efforts from the same checkpoint. The
probe never touches the liquid directly. The pad receives a water impulse
at each vertex, so the negative sum gives the impulse on the water.

```python
import numpy as np

from robophysics import World
from robophysics.contact import Sphere
from robophysics.elastic import Elastic, SoftBody
from robophysics.experiments import sliders
from robophysics.liquid import Liquid

arm = sliders([0], [[0, 0, 1]], [0.1], gravity=0)
pad = SoftBody.block(
    (0.04, 0.04, 0.02),
    (2, 2, 2),
    Elastic(900, 7500, 18000),
    origin=(0.04, 0.04, 0.06),
    split="alternating",
)
points = np.indices((8, 8, 4)).reshape(3, -1).T
water = Liquid(0.005 * (points + 0.5) + 0.04, 0.005**3, (12, 12, 12), 0.01)
world = World(
    dt=0.0001,
    arm=arm,
    q=[0.09],
    spheres=[Sphere(1, (0.06, 0.06, 0), 0.01)],
    materials={"pad": pad},
    liquid=water,
    iterations=12,
)
initial = world.state_dict()
for effort in (0.0, -2.0):
    world.restore(initial)
    impulse = 0.0
    for _ in range(40):
        state = world.step({"arm.effort": [effort]})
        impulse -= state["material.pad.liquid_impulses"][:, 2].sum()
    print(effort, "N at the slide,", round(impulse * 1000, 4), "mN s to water along z")
```

Over 4 ms the downward push delivered about −0.044 mN s along z in this
configuration. The unloaded run gave zero to the displayed precision.
This short comparison checks the direction of transfer. Test smaller
steps and finer grids before using the magnitude for design.

### Pressing a pad on a table

A flat tool can touch a sheet even when all three vertices of a triangle
lie outside the tool. For each candidate triangle, RoboPhysics clips the
contact patch against the oriented box faces and distributes each contact
impulse among the triangle's vertices. The opposite impulse acts at the
contact point on the box, so an off-center hit can rotate a free box or
load a robot joint.

Here a slide presses a soft block against a finite tabletop. Both start in
contact with the block. With gravity off, the difference between the two
load magnitudes measures the rate of change of the block's vertical momentum.

```python
from robophysics import World
from robophysics.contact import LinkBox
from robophysics.elastic import Elastic, SoftBody
from robophysics.experiments import sliders
from robophysics.scene import Fixed, StaticScene

pad = SoftBody.block(
    (0.04, 0.04, 0.04), (2, 2, 2), Elastic(700, 16000, 45000),
    origin=(-0.02, -0.02, 0), split="alternating",
)
stamp = LinkBox(1, (0, 0, 0), (0.025, 0.025, 0.005))
table = Fixed((0, 0, -0.01), half_extents=(0.1, 0.1, 0.01))
world = World(
    dt=0.0001,
    arm=sliders([0], [[0, 0, 1]], [0.1], gravity=0),
    q=[0.045], spheres=[stamp], materials={"pad": pad},
    scene=StaticScene([table]), iterations=12,
)
for _ in range(5):
    state = world.step({"arm.effort": [-2.0]}, steps=20)
    stamp_force = state["material.pad.probe_impulses"][0, 2] / world.dt
    table_force = state["material.pad.fixed_impulses"][0, 2] / world.dt
    print(round(stamp_force, 3), round(table_force, 3))
```

The readings are the forces on the tool and table along z, averaged
over the last physics step of each call. At 2 ms the block pushes up on
the tool with about 0.35 N and down on the table with about 0.01 N.
By 10 ms both loads are about 1.5 N. A timestep check on this mesh gave
0.735, 0.731 and 0.730 mm of compression at 10 ms for steps of 100, 50
and 25 µs. The downward impulse on the table was 4.831 mN s to the
displayed precision in all three runs. To recover the total impulse,
sum the readings after every individual step.

### Building a scene

- Supply `materials={"pad": solid, "cover": sheet}` with distinct
  [SoftBody and Sheet](deformable-materials.md) objects. Names must be
  Python identifiers. Set pins and initial velocities before constructing
  the world. Use `stitches=[Stitch("cover", i, "pad", j)]` from
  `robophysics.contact` for coincident vertices. Material order and seam
  order form part of the checkpoint model.
- Pass `Sphere`, `LinkBox` or `LinkMesh` probes in `spheres`. For URDF robots, set
  `exact_boxes=True` when loading box geometry and pass
  `**robot.world_options()` to the world. The standalone robot material
  helpers still require spherical probes.
- Free spheres and boxes in `bodies` and fixed spheres and boxes in a
  `StaticScene` exchange normal and friction impulses with the material
  triangles. The floor applies to all deformable surfaces. For a solid,
  `floor_friction` sets its floor friction.
- Pass one [Liquid](fluids.md) with optional `tank_origin=(x, y, z)` in
  world meters. Particle positions use tank coordinates. Mesh vertices,
  robot and rigid body positions use world coordinates. A liquid can run
  alone or with any subset of the other systems. Use `Tank` for a lumped
  hydraulic inventory. A particle grid and a hydraulic circuit do not
  exchange fluid automatically.

### Contact between deformable objects

Pass `material_contacts=[("cloth", "pad", 0.3)]` to let a loose sheet
slide over a block with a Coulomb friction coefficient of 0.3. Each pair
can contain two sheets, two solids or one of each. The solver sweeps
vertices against triangles and edges against edges, then alternates
contact with the internal material constraints. It records the net
impulse on the first object in `material.contact_impulses` in input order.
The other object receives the opposite impulse.

Each sheet contributes half its thickness to the clearance. Two solids
can start in contact. When the separation is zero, the solver uses
outward triangle winding and area-weighted vertex normals to resolve
local contact as the surfaces bend. Start interlocking shapes with a
gap. Initial intersections can leave the normal undefined. Omit pairs that
share stitched vertices. Unlisted pairs have no direct collision.

### Mesh tools and supports

Use a `TriangleMesh` in `StaticScene` for a two-sided support with arbitrary
openings or concavities. To move an open or concave surface with a robot
link, pass `surface_tools=[(link_index, mesh)]` to a CPU `World`. Give
vertices in the link frame, in metres. The link supplies the mass and
inertia. The mesh supplies the contact geometry and friction.

```python
from robophysics import World
from robophysics.elastic import Elastic, SoftBody
from robophysics.experiments import sliders
from robophysics.mesh import TriangleMesh

pad = SoftBody.block(
    (0.04,) * 3, (2,) * 3, Elastic(700, 16000, 45000),
    origin=(-0.02, -0.02, 0), split="alternating",
)
pad.pinned[:] = pad.x[:, 2] == 0
blade = TriangleMesh(
    [(-0.03, -0.01, 0), (0.03, -0.01, 0), (0, 0.025, 0)], [[0, 1, 2]],
)
world = World(
    dt=0.0001, arm=sliders([0], [[0, 0, 1]], [0.1], 0),
    q=[0.04], v=[-0.2], surface_tools=[(1, blade)], materials={"pad": pad},
)
state = world.step()
print(state["material.pad.tool_impulses"][0] / world.dt)
```

Each surface tool contacts sheets and soft solids only. Its camera
instance is `tool.0`, `tool.1` and so on in input order. For direct
interaction with rigid objects or water, use closed convex components
with `LinkMesh` in `spheres`. Use `Body.from_solid` for a free rigid
component. Avoid representing the same contact face twice.

A tool made from two disjoint tips can straddle a soft block.
The solver checks swept vertices against triangles and crossing edge pairs
on each tip. Contact transfers a force to the mesh vertices and a reaction
at the corresponding point on the tool, including the moment arm. A sheet
needs clearance for half its thickness on either side. Start surfaces
without interpenetration.

### Friction and angular momentum

A dry contact transfers an impulse to the vertices of a sheet or soft
solid according to their barycentric weights. The rigid body receives the
opposite impulse at the same weighted point. This matters for sliding
contact. A sheet carries momentum on its middle surface, and applying
friction half a thickness away would introduce an artificial torque.
Thickness still sets the contact gap. The solver evaluates both moment
arms at the start of the step. Refine the timestep for fast rotations.

### Moving machinery and water

A slide or hinge in `Machine(fixtures=[...])` can now press a soft
block or move a paddle through water. The solver maps contact at each
point to the fixture axis, including the moment about a hinge. A gear
can carry the response to another fixture. Both spheres and boxes
participate, including all parts of a compound fixture.

For a robot, supply `LinkBox` or `LinkMesh` in `spheres` to use the
tool geometry on the particle grid. Mesh contact uses convex components
and the liquid's mesh margin. A grid node inside a tool transfers a
normal impulse and updates the velocities of all connected parts before
the next node. Features smaller than the grid spacing can miss contact.
Check a finer grid before interpreting force measurements.

### Applying loads and reading the result

The following fields appear when the corresponding geometry is present.
All impulses refer to the final physics step. To accumulate them across a
control interval, use a loop as above. Calling `step(steps=n)` returns only
the last readings.

| Key | Quantity |
| --- | --- |
| `material.pad.force` | Persistent external force in N per vertex, shape (vertices, 3) |
| `material.pad.targets` | World positions in m for all vertices. Only pinned rows drive motion. Writable if there are pins |
| `material.pad.position`, `material.pad.velocity` | Mesh vertices in m and velocities in m/s |
| `material.pad.probe_impulses`, `material.pad.body_impulses` | Dry impulses on each robot probe or free body from the pad, in N s |
| `material.pad.tool_impulses` | Dry impulses on each link-mounted surface tool in input order, in N s |
| `material.pad.fixed_impulses` | Dry impulses from the pad on each fixed shape in scene order, in N s. Includes static triangle surfaces |
| `material.pad.liquid_impulses` | Impulses on pad vertices from water, in N s |
| `material.pad.reaction` | Net constraint impulse on each solid vertex, including pins |
| `material.stitch_impulses` | Seam impulses on first endpoints in input order, in N s |
| `liquid.position`, `liquid.velocity`, `liquid.ratio` | Particle coordinates, velocities and current volume divided by reference volume |
| `liquid.boundary_impulses` | Direct water impulse on each robot probe, in N s |
| `liquid.boundary_moments` | Angular impulses about robot probe centers in N m s, present for nonspherical tools or fixtures |
| `liquid.fixture_impulses`, `material.pad.fixture_impulses` | Linear impulses in N s on each fixture summed over its parts |
| `liquid.body_impulses` | Direct water impulse on each body, linear in N s followed by angular in N m s |

`world.contacts` still lists rigid impacts. `WorldCamera` assigns one
instance per named mesh (for example `material.pad`) and one for
`liquid`. It draws the deformed triangles and octahedral particle markers.
Checkpoints preserve the liquid velocity gradients, material relaxation,
plastic rest angles, warm starts and controls. A rejected step rolls back
the entire call, including earlier steps in the same call.

### Inspecting a scalar step

```python
state = world.step(actions)
report = world.diagnostics(max_penetration=0.0002, max_constraint_error=1e-6)
print(report.stable, report.violations, report.contact_count)
print(report.mechanical_energy, report.energy_drift)
print(report.substeps, report.solver_iterations)
```

The report measures the current endpoint. It recomputes rigid overlap in
metres from the poses of free bodies, link probes, floors and fixtures,
including contacts that no longer exert a force. Static triangle scenes
and worlds without rigid geometry return `None` for this measurement.
Overlap excludes deformable contacts. The constraint error is the largest
absolute position residual among joint couplings, anchor closures, rods
and gears, in metres or radians according to the coordinate.

By default the report flags overlap above 0.1 mm or a constraint error
above 10⁻⁶. Pass `None` to disable a limit. `stable` is false for a measured
violation, true when all requested limits pass and `None` if a requested
measurement is unavailable or all checks are disabled. These are local
numerical checks. A passing report cannot establish long-term stability.

Energy in joules includes kinetic and gravitational energy, fixture springs
and unfractured soft solids. The signed change over the last successful
step call includes external work and dissipation. Only enable
`max_energy_error` when the absolute change makes sense for the experiment.
Motors, other machine components, sheets, liquid, stitches, fracture and
bonded networks leave these energy fields unavailable. A reset, restore or
direct point impulse starts a fresh interval. Rejected calls preserve the
previous report. Solver iterations count rigid solver passes across accepted
substeps. The [event solver](rigid-manipulation.md#repeated-sphere-impacts-within-a-tick)
reports zero passes and counts its chronological contacts instead.

For the iterative solver, `contact_error` measures the largest remaining
normal correction in m/s across all accepted substeps. For each contact
the solver evaluates one more normal impulse update at the final velocity,
clips it at the contact's lower impulse bound and converts that change to
speed using the effective inverse mass and compliance. A separating pair
with zero load needs no correction. This metric covers rigid contact
normals. It excludes friction convergence and material strain.

### Adaptive physics steps

Use `state, count = world.step_adaptive(actions, max_substeps=32, max_travel=0.002)`
to advance one control tick. The world first tries its normal timestep.
A numerical failure, a flow stability limit or too much motion rolls
back the attempt. The next attempt doubles the number of equal physics
steps up to the budget. If the last attempt fails, the original state
and contacts remain intact and the error propagates.

You can also supply `max_penetration`, `max_constraint_error` and
`max_energy_error` to `step_adaptive`. All three are off by default. Each
checks the endpoint of the trial tick before committing it. An unavailable
measurement raises `ValueError`. For example, a 0.5 kg slider with a
500 N/m spring displaced 20 mm in zero gravity needs four substeps to keep
the absolute energy change below 0.003 J over its first 10 ms tick.

If a rigid stack needs more contact iterations, set an error limit in
m/s and an iteration budget per substep.

```python
state, count = world.step_adaptive(max_contact_error=1e-4, max_iterations=512)
report = world.diagnostics(max_contact_error=1e-4)
print(report.contact_error, report.solver_iterations)
```

The solver begins with the world's configured iteration count, then doubles
the number of passes up to the budget. Each continuation reuses the
normal, friction, spin and joint-stop impulses. If a substep still exceeds
the limit, the world retries the tick with shorter substeps. Without
`max_iterations`, only the timestep can change. Coupled continuum models
require fixed contact iteration counts. The event solver has no iterative
contact residual.

With an adaptive iteration budget, the scalar CPU solver groups independent
contacts into islands. Free bodies connected by a chain of contacts share
an island. For robots and moving fixtures, the solver also follows nonzero
entries in the constrained inverse mass matrix, contact Jacobians and
impulse responses, including spin. Two grippers handling one load stay
together. Grippers that only share a fixed workbench can solve separately.
The solver recomputes the groups each substep as contacts change.

Each island stops at its own residual threshold. Parallel Numba workers
run when there are at least as many islands as workers and at least 4,096
possible row updates. Small free-body scenes with at most two bodies
use a single solve. Unloaded joints still enforce friction and stops.

`contact_islands` reports the largest number of groups found in a substep
(zero when grouping did not run). `solver_iterations` adds the longest
solve in each substep. `contact_row_updates` counts all individual contact
row visits, including contacts that produce zero impulse.

For repeated rigid contacts, construct the world with
`warm_start=True`. Each substep matches nearby contact points on the same
pair and projects the saved impulses onto the current friction cone. The
solver skips compliant, adhesive and rolling resistance contacts, resolved
flights, and rows with normal speed or target magnitude at least 0.1 m/s.
`report.warm_starts` counts reused points across accepted substeps.
`step()` keeps its fixed pass count. Use the adaptive budget above to
reduce passes when the saved loads already balance the scene.

Checkpoints include the cache only when enabled. Reset, an external link
impulse or a different substep duration clears the history. Failed attempts
leave it intact. When editing a checkpoint to teleport bodies, clear
`checkpoint["warm_start"]["contacts"]` before restoring. Warm starts
require iterative rigid contacts. Event integration and coupled materials
do not support this option.

The optional travel limit in meters compares endpoints of each substep
for particles, deformable vertices, sphere centers and box corners.
The sphere event solver tracks total travel through rebounds. For other
solvers this check cannot detect a full revolution or curved path between endpoints.
Pinned targets interpolate over the tick. Motor electronics and command
delays advance once per tick. Contact impulses and instantaneous forces
describe the final substep, with duration `world.dt / count`, except
that the sphere event solver retains impacts from the entire tick. A checkpoint
still counts whole control ticks. Use the same adaptive settings on replay.

### Limits

Choose a fixed step within each solid's `max_dt` and the liquid's
[stability bounds](fluids.md). Large deformations, rapid motion or
compression can still reject a step. The solver checks volume and speed
as the flow evolves. Ordinary `step()` always uses that fixed step. Both APIs enforce the constructor bounds.

This path supports one scalar CPU world with a fixed particle count.
`WorldBatch` rejects scenes with deformable surfaces or particle liquid.
A [bonded network](#bonded-materials) can share the scalar world with both.
For one soft solid in contact with a fixed-base robot with spherical tools,
a network or both, use [CudaMixed](cuda.md#particles-and-soft-solids-on-cuda)
to run independent lanes on the GPU.
Robot probes and free bodies can touch water and deformable surfaces in
the same step. Fixed shapes support deformable objects but do not form
tank walls. Distinct deformable meshes interact through explicit contact
pairs, stitches, shared water or a rigid intermediary. Box and mesh contacts
use linearized motion within a step. Reduce the step for rapid rotation or
fast motion across an edge.

Existing scenes that combine a static scene with deformable materials now
include `fixed_impulses` in their state. Recreate checkpoints for those
scenes before comparing runs.

## Position and velocity drives

Use `JointDrive` with an effort-rated arm in `World` or `WorldBatch`.
Gains and targets follow the robot's joint order. This example drives
the shoulder toward an angle and controls the elbow's velocity.

```python
from robophysics.urdf import load_urdf
from robophysics.world import JointDrive, World

robot = load_urdf("benchmarks/validation/two_link.urdf")
drive = JointDrive(kp=[80, 0], kd=[8, 1])
world = World(dt=0.001, joint_drive=drive, **robot.world_options())
state = world.step({"arm.target_q": [0.5, 0], "arm.target_v": [0, -0.25]}, steps=10)
print(state["arm.q"], state["arm.v"], state["arm.effort"])
```

Each tick computes `feedforward + kp * (target_q - q) + kd * (target_v - v)`
and clips the result to the joint effort ratings. The solver then applies
gravity, friction, stops and contact forces. Targets can extend beyond a
stop to maintain pressure. Continuous angles use unwrapped radians.
Position targets start at the initial pose. Velocity and feedforward start
at zero. Use zero position gain for velocity control or zero gains for
direct feedforward. Feedforward inputs must stay within the joint ratings.
Choose gains for the joint inertia and timestep. Excessive gains can
cause oscillation. This model omits motor lag and electrical dynamics.

## Reproducible rollouts

Save `world.state_dict()` with `json.dump(..., allow_nan=False)`.
Rebuild the world with the same model and call `world.restore(snapshot)`.
Version `robophysics.world/1` includes an integer tick, persistent inputs,
dynamic state, hysteresis flags and last component readings. The SHA-256
`world.model_id` binds a snapshot to its component graph, fixed physical
parameters, geometry, solver options and timestep. Restore checks version,
model, keys, shapes, numeric bounds and orientation before modifying state.
It clears the last contacts, which have no effect on future steps. The
initial reset target stays unchanged. A checkpoint contains data only and
requires a matching constructor. Keep the source revision and dependency
versions with experiment records.

The stepper uses no random draws. Record external action sequences and
any random seeds used to generate them. Exact replay tests use the same
software, backend and precision. Across devices, math libraries and package
versions compare numerical errors and discrete events explicitly. The model
identifier checks compatibility. It does not authenticate a snapshot.

## Poses and force intervals

`WorldBatch.poses(links=True)` returns detached [worlds, 4, 4] transforms on the
simulation device. Keys are `body.N`, `probe.N` and optional `link.N`. Matrices
map column vectors to world space in metres. Probe frames use the collision
centre and principal axes. Use link frames with local visual transforms for
authored meshes. Fixtures and deforming meshes need their own bindings.

`obs, forces = batch.step_forces(["probe.0", "body.0"], controls, steps=20)`
returns the same final observation as step, plus average world-frame rigid
contact force on each selected site in N. Each force sums signed contact impulses
over the entire interval and divides by its duration. The separate particle
solver reports material.pad_force in its own state. [Repeated grasp and release](robotics-readiness.md#repeated-grasp-and-release)
uses these force intervals in a batched controller.

## Batch functional worlds on CPU or CUDA

A `WorldBatch` starts every lane at the supplied world's current state.
All lanes share topology. [Density and sliding friction](cuda.md#vary-physics-within-a-batch)
can differ by lane. Pass a single action in the scalar world's
shape to broadcast it, or add a leading dimension for per-world actions. Outputs are independent float64 or boolean arrays
on CPU and tensors on CUDA. NumPy is sufficient for CPU. Install the
package's `cuda` extra for GPU use.

```python
import numpy as np
from robophysics.functional_examples import make_dispenser
from robophysics.world import World
from robophysics.world_batch import WorldBatch

world = World(make_dispenser(), dt=0.002)
batch = WorldBatch(world, 4096, device="cpu")
# With device="cuda", call batch.capture() once to replay a CUDA graph.
force = np.arange(4096) % 2
result = batch.step({"fixture.0.effort": force}, steps=500)
print(result["tank.1.volume"][:4] * 1e6)
saved = batch.state_dict()
batch.reset([0, 2])
world.restore(saved[1])
batch.restore(saved)
```

`batch.time` tracks each lane. Selective reset restores only those indices.
Nominal lanes export scalar checkpoints accepted by `World.restore`.
A lane with changed dynamics must be restored into a batch lane with
matching coefficients and base model.
Batch restore checks every checkpoint before replacing any state. Use this
to initialize different charges, joint positions or water levels. Export
copies data to the host. Keep it outside the high-frequency stepping loop.
A numerical failure rolls back the whole call, including controls and time.

For a rigid batch, `step_adaptive` advances one tick with a shared
contact iteration budget. It returns the state and a report with the
pass count and a vector of projected normal errors in m/s.

```python
from robophysics.rigid import Body

stack = [Body(0.2, [0, 0, 0.025 + i * 0.05], radius=0.025) for i in range(4)]
world = World(dt=0.002, bodies=stack, floor=0, iterations=2)
batch = WorldBatch(world, 16)
state, report = batch.step_adaptive(max_contact_error=1e-4, max_iterations=128)
print(report.solver_iterations, report.contact_error.max())
```

Pass counts double from the configured minimum until every lane meets
the tolerance or the budget runs out. Each round retains existing impulses.
The timestep stays fixed. A failed check raises `BatchFailure`, whose
`lanes` identifies the offending worlds. The batch restores all states,
controls, contacts and ticks. CUDA keeps the error vector on device and
synchronizes between rounds to decide whether to continue. Adaptive calls
bypass a captured graph. Subsequent fixed steps can still replay it.

To reuse loads across ticks, pass `warm_start=True` when building the
source `World`. Each CPU or CUDA lane keeps its own cache. The adaptive
report's `warm_starts` vector counts matched points per lane. Selective
reset restores only the chosen lanes to their initial caches. An imported
scalar checkpoint with a shorter substep duration starts cold in the
fixed-timestep batch. Matching costs time and memory, particularly for
large contact patches. Measure runtime on your scene.

| Feature | World | WorldBatch |
| --- | --- | --- |
| Slides, hinges, friction, latches, gears and lead screws | Yes | Yes |
| Sensors, water tanks, mounted loads, valves and pumps | Yes | Yes |
| DC circuits | General resistive networks | Independent series paths in parallel across each battery, up to one switch per path |
| Heat | Includes stiff flux solve | Constant conductance matrix with diagonal at most 10,000 times capacity divided by timestep |
| Articulated arms and probe contacts | Yes | Hinge, slide and welded links with sphere, box and convex mesh probes, joint limits and dry friction |
| Free bodies | Spheres, boxes, convex and compound shapes | Spheres, oriented boxes and convex compounds with translation and spin |
| Static scene | Floor, fixed primitives and triangle meshes | Floor, fixed spheres, oriented boxes and triangle surfaces |
| Robot self-contact | Explicit `LinkPairs` | Same pairs in every lane, separate impulses per lane |
| Compliant contact and suction | Yes | Yes, including patch spin |
| Adaptive contact passes | Per island for independent robot and body contacts | Shared by default, per island with [CUDA robot contacts](cuda.md#parallel-robot-contacts-on-cuda) |
| [Chronological sphere impacts](rigid-manipulation.md#repeated-sphere-impacts-within-a-tick) | Yes | CPU and CUDA, including graph replay |
| Adaptive timestep subdivision | Yes | No |
| Persistent rigid contact cache | Optional | Per lane, including CUDA graph replay |
| Joint slip regularization | Yes | Yes |
| Named deformable meshes, stitches and particle liquid | Yes, with the limits above | No |

Unsupported configurations raise an error during batch construction.
CUDA graph capture records a fixed step without advancing time. It is
optional. Input values, resets and restored state still take effect after
capture. Use the same CUDA device for graph capture and stepping.

### Contact-free throughput measurements

Run the following from the source checkout. Add `--worlds 65536 --repeats 3`
for the larger run.

```sh
OPENBLAS_NUM_THREADS=1 python -m benchmarks.worlds
python -m benchmarks.worlds --device cuda
```

Each timed call advances a dispenser for 500 steps with fixed controls.
It includes action ingestion, state backup, output copies on the execution
device and synchronization. Setup, one warmup, graph capture, reset and
host checkpoint export are outside timing. The four input classes are a
weak press, blocked outlet, half opening and full opening. Each is compared
against scalar simulation, and all final lanes are checked against their
class. The samples delivered 0, 0, 47.00 and 87.61 mL respectively.

| Independent worlds | CPU i9-12900K | CUDA RTX A6000 | Timed repetitions |
| ---: | ---: | ---: | ---: |
| 4,096 | 10.41 million | 10.82 million | 5 |
| 65,536 | 5.08 million | 104.73 million | 3 |

Rates are median world-steps per second on this host. One world-step
advances one dispenser by 2 ms. The largest CPU run varied from 3.56 to
6.45 seconds. These measurements describe the contact-free dispenser
with one control update per 500 steps. Different networks, control rates,
hardware and system load can change throughput significantly.

## Robot contact and feedback

The same constructor works for a single station and independent batches.

```python
from robophysics.fill import dispense, make_station, scale_ml
from robophysics.world_batch import WorldBatch

world = make_station()
batch = WorldBatch(world, 3)
final = dispense(batch, [40, 80, 120])
print(scale_ml(final))
world.restore(batch.state_dict()[1])
print(world.time, world.observe()["battery.0.charge"])
```

Use `WorldBatch(world, 3, device="cuda")` and `batch.capture()` before
`dispense` for CUDA graph replay. Run `python -m robophysics.fill` for
the complete example. Both paths use a 2 ms physics step.

### What moves the valve

The example uses one rotary robot joint and two spherical fingers.
One finger pushes the lever to open the tap and the other pushes it
back. Each joint torque comes from a position and velocity controller.
The controller only sends `arm.effort`. It reads the robot encoders
and the position and velocity of a spring scale every 10 ms.

Lever travel sets the orifice opening and operates a switch. A DC motor
accelerates the pump shaft and its winding heats up under load. Water
flows uphill when the available pressure is sufficient. The increasing
mass of the receiving tank compresses the 100 N/m scale. The controller
subtracts the dry load and uses the measured rate of compression to
anticipate another 150 ms of flow and sensor lag. It reserves the final
0.5 s of the 2.8 s run for closing even if the target is unreachable.
The target volume controls the stopping condition. The actual tank
volume is only used for evaluation.

The controller assumes a tared scale, water at 1 g/mL, ideal joint
readings and this station's travel and response time. Different
geometries, fluids and scale dynamics require retuning. Inspect the
achieved fill after timeout. Removing the finger probes leaves the
lever closed. With zero charge the lever moves and the pump stays off.
An empty tank also gives zero delivery. These are simulated controls.

### Batched dynamics and contact measurements

For a robot with J joints and B free spheres, send `arm.effort` with
shape (J,) or (worlds, J), and `forces` and `torques` with shape
(B, 3) or (worlds, B, 3). An arm's gravity also acts on its fixtures
and free bodies. Batched gravity and the water head model use Earth's
gravity in this example. Joint inertia, gravity, Coriolis and centrifugal
effects are recomputed each step. Gear groups share one velocity, so
impulses reflect through the transmission to the other fixtures.

`batch.contacts` contains fixed candidate pairs for the last step.
Each record has `receiver` and `other` labels plus world-space
`point`, `normal` and `impulse` arrays of shape (worlds, 3).
For example, `probe.0` and `fixture.0.0` identify the first robot
probe and the first primitive of the first fixture. The impulse acts on
the receiver. Divide by `batch.dt` for the average contact force in N.
Only nonzero impulses indicate loaded contacts. Reading these arrays
returns detached copies. Restoring a checkpoint clears contact readings.

For convex meshes, the batch solver uses per-component triangle and edge
distances for spheres, all vertices for floor contact and one representative
point per convex pair on the separating axis. The scalar solver retains
larger face patches. Expect differences in rocking and friction moments.
Use low-poly hulls since edge pairs contribute quadratically to memory and work.

This path uses dense matrices and a fixed set of candidate pairs. Work
grows quadratically with free sphere count. Use small scenes and check
convergence by decreasing the timestep and increasing solver iterations
for tightly constrained contacts. The projected impulse iterations can
leave residual penetration. Joint-limit failures outside tolerance
or coincident sphere centers roll back the call. No continuous collision
guarantee is provided. The liquid here uses lumped tank inventories and
pressure-driven flow. There is no jet impact or particle fluid coupling
in this batch path.

### Feedback benchmark

```sh
OPENBLAS_NUM_THREADS=1 python -m benchmarks.fill --worlds 128
python -m benchmarks.fill --worlds 4096 --device cuda
```

The four input configurations repeat across the batch. The aperture
multiplier represents a restriction in the line, independent of lever
position. Each lane's final observations are checked against a separate
scalar simulation for its inputs using absolute and relative tolerances
of 1e-8. The benchmark requires delivery within 2 mL, a settled scale
reading within 0.01 mL of the tank volume and a closed handle.

| Target | Aperture multiplier | Delivered |
| ---: | ---: | ---: |
| 40 mL | 1 | 41.33 mL |
| 80 mL | 1 | 80.41 mL |
| 120 mL | 1 | 120.63 mL |
| 80 mL | 0.65 | 81.01 mL |

One run of 1,400 physics steps with 280 controller updates took
2.35 s for 128 CPU worlds on an i9-12900K and 5.71 s for 4,096 CUDA
worlds on an RTX A6000. The timer includes sensor sampling, feedback and synchronized
batch steps. It excludes setup, graph capture, one initial step for the
aperture setting, and comparison with the scalar solver. These workloads
use different batch sizes. The comparison tests consistency of simulated
dynamics and gives no hardware calibration for the physical dispenser.

[Documentation index](README.md) · [RoboPhysics quickstart](../README.md#install-and-run)

### Batched box contacts

Free boxes, robot link boxes and fixed or fixture boxes use separating
axes and clipped faces or an edge contact. The solver reserves eight
candidate points per box pair. Inspect nonzero impulses for active hits.
Candidate count grows quadratically with the number of boxes. The batched
midpoint rotation uses a fixed iteration budget for CUDA capture. Reduce
the timestep for fast spin if the iteration fails to converge. Use the
single-world solver for larger patches on arbitrary convex and compound solids.

## Suction and contact layers

A `SuctionCup` uses an existing spherical probe as its contact point.
Its unit axis is link-local and points toward the object. Provide a
positive pressure difference in Pa per cup, in declaration order.
For example, the following configuration uses a fixed overhead cup.
Change the probe link to attach it to a moving tool.

```python
from robophysics.contact import Sphere
from robophysics.rigid import Body
from robophysics.surfaces import SuctionCup
from robophysics.urdf import load_urdf
from robophysics.world import World

robot = load_urdf("benchmarks/validation/two_link.urdf")
options = robot.world_options()
options["spheres"] = [Sphere(0, (0, 0, 0.11), 0.01)]
box = Body(0.2, [0, 0, 0.075], half_extents=[0.025] * 3)
cup = SuctionCup(probe=0, axis=(0, 0, -1), radius=0.008)
world = World(dt=0.001, bodies=[box], cups=[cup], **options)
held = world.step({"arm.vacuum": [30000]}, steps=10)
released = world.step({"arm.vacuum": [0]})
```

The rim must fit a planar box face or the facing hemisphere of a free
sphere within tolerance. A cup seals against the first qualifying payload in model order.
Maximum pull is pressure times disk area. The friction cone uses the
remaining compressive load including vacuum preload. The solver releases
when pressure vanishes or the rim loses its seal. The model has no pump
transient, bending moment or leak dynamics.
Use a wrench to read tensile forces. Touch reports compression only.

Pass `surfaces={"body.0": Surface(friction=0.6, stiffness=1000, damping=20)}`
to either world through the scalar constructor. Import `Surface` from
`robophysics.surfaces`. Keys select `probe.i`, `body.i`, `fixture.i`,
`fixed.i` or `floor`. Stiffness (N/m) and damping (N s/m) are per contact
point. Two compliant layers combine in series with damping weighted by
the squared displacement share. Friction combines by geometric mean.
`Surface.layer(material, area=..., thickness=..., friction=...)` uses
the tangent Young's modulus of an `Elastic` material and assumes uniform
compression over the supplied patch area in m². This models small local
indentation. Use `contact.step_elastic` for a deforming volume.

For a finite circular pad set `pad_compliance=PadCompliance(40000, 20,
patch_radius=.003)` on a World with compliant probes. The shared friction
limit couples sliding and twisting. Wrenches include the spin moment.
On WorldBatch, `record.spin_impulse` is a per-lane array in N m s for
these patches and None for ordinary point contacts.

## Motor response

A world with joint effort limits can take a `motor` argument. Each
coefficient accepts a scalar or a vector in joint order. Delay is a
single integer count of physics ticks.

```python
from robophysics.actuation import JointMotor
from robophysics.urdf import load_urdf
from robophysics.world import World, JointDrive

robot = load_urdf("benchmarks/validation/two_link.urdf")
motor = JointMotor(time_constant=0.012, delay=2, no_load_speed=[12, 18],
                   efficiency=0.9, backlash=0.001)
world = World(dt=0.001, motor=motor, joint_drive=JointDrive([80, 20], [8, 2]),
              **robot.world_options())
state = world.step({"arm.target_q": [0.1, -0.2]}, steps=10)
```

With a position drive, backlash is a hysteretic deadband of total width
`backlash` in m or rad on the requested position. Without a drive, set
backlash to zero and control `arm.command` in N or N m. The effort request
passes through an integer delay and a first-order response with time
constant in seconds. The motoring limit decreases linearly to zero at
the specified no-load speed. Braking can use the full rating. Efficiency
scales the output in both directions. These coefficients approximate joint
behavior without solving a motor circuit or gear-tooth impact.

`arm.effort` records applied effort and `arm.motor_effort` records the
filtered request before losses. Checkpoints include the delay queue
(`arm.pending`) and position memory (`arm.gear_q`) when present.

### Voltage-driven elastic actuators

Use `motor=SeriesMotor(12, 1.2, .01, .04, .0001, 10, 100, .4, 3, .1)`
from `robophysics.actuation` with `effort_limits` and the `arm.voltage`
action. The arguments give voltage rating, ambient resistance, inductance,
torque and back-EMF constant, rotor inertia, reduction, output stiffness
and damping, winding heat capacity and cooling conductance. Read
`arm.current`, `arm.rotor_q`, `arm.rotor_v`, `arm.winding_temperature`
(K) and transmitted `arm.effort`. Zero voltage shorts the motor.
Winding resistance increases with temperature. The transmission force
saturates at the joint rating. Current is unrestricted. Rotor and circuit
are solved together at the start-of-step joint velocity. Use a short
timestep for stiff transmissions or light links and verify convergence.

## Bonded materials

`World(..., material=BondedMaterial(...))` from `robophysics.bonded`
couples a robot with spherical probes to a network of point masses in
World and WorldBatch. Supply XYZ `points` in metres, index pairs in
`bonds`, mass per node in kg, node radius, axial and contact stiffnesses
in N/m and damping in N s/m. Optionally pin node indices. The
[press task](../robophysics/tasks_data/snap_strip.json) gives a full model.

At the start of a step, each intact bond adjusts its rest length when
elastic extension exceeds yield_strain times original length in either
direction. Tensile strain relative to the original length at or above
break_strain permanently removes the bond. Both limits default to infinity.
Read material.rest_length, material.intact and material.loss for permanent
set, connectivity and cumulative elastic energy released by yielding and
fracture in J. Loss excludes viscous and sliding dissipation.

Use material.force for persistent per-node forces. Read material.position,
material.velocity and material.pad_force for node motion and net reactions
on the probes. Touch, wrench and contact events use the node center for
force application. The collision radius gives the contact onset. Record
individual nodes with camera IDs node.0, node.1 and so on.

For loose grains set `particle_contacts=True` and pass an empty bond list.
For a breakable structure, enable the same flag so fragments collide
once their bonds fail. Contact between nodes uses a compliant normal
force and Coulomb friction. Nodes carry linear momentum only.

In a CPU `World`, combine `material=network` with `materials={"pad": pad}`
to catch fragments on a soft solid or sheet. A robot is optional when a
surface or liquid is present. To study a submerged network alone, pass
`material=network, liquid=water`. The floor projection alternates with
surface contact so the floor can support a grain under load. Read its
impulse on each particle in `material.floor_impulse`. Each node contacts the actual triangles and transfers
an equal and opposite impulse to the mesh. Read the impulse on each node
in `material.pad.node_impulses`. Add `liquid=water` for a shared grid and
read `material.liquid_impulses` for the water impulse on each node.
Network scenes support a floor and spherical robot probes. Free rigid
bodies, fixtures and static scenes remain unsupported with a network.
Network damage severs bonds. To release faces in a solid, enable
[tetrahedral fracture](deformable-materials.md#tetrahedral-fracture) on that body.
Use diagonal bonds for shear resistance. This explicit model targets
small networks. Check results at a shorter timestep, especially when a
light tool touches several nodes. The timestep guard bounds the isolated
network and does not include the articulated tool's effective mass.

### Time-major controls

`world_batch.rollout({"arm.effort": effort}, stride=5, fields=("arm.q", "arm.v"))`
accepts physical controls with shape (steps, lanes, joints). For other
actions use the same two leading dimensions followed by the corresponding
per-world field shape. Each control is held for five ticks in this example.
The returned arrays contain steps+1 samples starting at the current state.
The batch advances to the last sample. A failed rollout restores every lane.
Only selected fields are copied at control boundaries. CUDA data stays on
device and the solver checks its failure flags once per sequence.

Run `python -m benchmarks.robot_batch --device cuda --worlds 128 1024`
to time three-finger pickup after graph capture and warmup. Half the lanes
retract one finger. The benchmark checks terminal ball height in every lane.
Timing includes control validation, physics and three state traces. It
excludes cameras, sensor postprocessing and disk writes.

Add `--fused` for the Triton contact kernel. This also works with
`WorldBatch(..., device="cuda", fused=True)` and CUDA
`TaskConfig.build(size, fused=True)`. One warp solves each lane's contacts
and joint limits. Dense systems wider than 32 velocities, arbitrary joint
bounds outside a contiguous prefix, dry joint friction and bilateral
constraints use the regular tensor solver. The fused kernel supports compliant spin patches. Floating-point order can differ.

A local RTX A6000 run gave the following world physics ticks per second.
The rates describe one scene after warmup and do not include image generation.

| Lanes | Tensor solver | Fused solver |
| ---: | ---: | ---: |
| 128 | 3,461 | 22,113 |
| 1,024 | 19,164 | 94,413 |

## Shared robots

Use one Team per interacting group and one WorldBatch lane per independent group.
Each member retains its URDF coordinates, inertial properties, passive joints and
limits. Mount rotations map local coordinates to the shared world. Load a moving
member with load_urdf(base_speed=(5, 10)) for six passive coordinates. This uses
bounded Euler pitch, so keep these bases away from vertical pitch. The separate
free_root rotation option applies to single robots only.

```python
from robophysics.team import Mount, Team
from robophysics.world import World
from robophysics.urdf import load_urdf

a, b = load_urdf("left.urdf"), load_urdf("right.urdf")
team = Team(dict(left=Mount(a), right=Mount(b, position=(0.6, 0, 0))))
world = World(dt=0.001, floor=0, **team.world_options())
positions = team.split(world.observe()["arm.q"])
```

Use team.pack(left=..., right=...) for full joint arrays including zero
passive entries. The task wrapper exposes only actuated entries. team.probes
maps names to global probe ranges. Cross-member probe contacts are enabled
by default. Supply local index pairs to Mount(self_pairs=...) for selected
self collisions. See [team_lift](../robophysics/tasks_data/team_lift.json)
for inline URDFs, material pairs, per-member wrench sensing and shared reward.
The two prismatic mechanisms lift by friction alone. Generate paired
demonstrations with robophysics.diversity.simulate("team_lift", seed=42).
