# Rigid manipulation

Run the benchmark commands from a [source checkout](../CONTRIBUTING.md#local-setup).

`robophysics.rigid.step` advances the robot and one freely translating and
rotating box, sphere or compound solid. Robot contact geometry consists of spheres
attached to links. The payload can also contact a horizontal table. A
projected Gauss-Seidel solve handles inelastic impact, Coulomb friction,
joint stops and dry joint friction. There is no attachment constraint.

This fragment shows the low-level call for an existing arm and its pad
geometry. For a runnable example with a built-in arm and payload, see
[Running the Panda](#running-the-panda).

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

## Moving convex and compound solids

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

## Passive drawers and doors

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
`Impact.fixture` identifies the moving fixture. A fixture has one independent joint.

Pass `fixture_contacts=True` to `step_bodies`, `step_scene` or scalar `World`
to solve contacts between moving fixtures. A sweep over expanded bounds
filters out distant pairs and parts on the same joint. Both joint Jacobians
enter the impulse solve. `Impact.other_fixture` receives the impulse and
`Impact.fixture` receives its opposite. Leave this off for ideal transmissions
with intentionally overlapping geometry. This is a discrete solver with
first-order prediction, so reduce the time step for rapid hinge motion.
Check travel against static geometry and liquid separately. These contacts
are outside the moving-pair solver. `WorldBatch` rejects this option.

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

To include a cabinet shell in both the contact model and the camera, load
its named fixed body in the same coordinate frame as the moving drawer.

```python
from robophysics.fixture_xml import load_fixed_body, load_fixture
from robophysics.panda import Panda
from robophysics.scene import StaticScene

pose = dict(origin=(0.53, 0.0, 0.29), yaw=-1.5707963267948966)
shell = load_fixed_body(path, "base", **pose)
drawer = load_fixture(path, "top_level", q=-0.07, **pose)
arm = Panda(scene=StaticScene(shell), fixtures=[drawer], link_collisions=True)
```

The fixed loader reads only direct box and sphere colliders on the named
body. It skips visual-only meshes and leaves all child bodies out, so a
drawer nested inside the base appears once. The selected body and its
ancestors must be stationary.

## Gear trains, belts and racks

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

## Fixed geometry and range sensing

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

## Pad compliance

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

## Running the Panda

Install with `python -m pip install -e '.[panda]'` for compiled kernels.
The default Panda uses a built-in articulated model. It needs only NumPy
to initialize and simulate, with no asset directory or external simulator.
The numeric parameters follow the robosuite 1.5.2 Panda and gripper
descriptions for trajectory compatibility. See the [robosuite license](../LICENSE-robosuite.txt).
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

## Panda contact comparison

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

[Documentation index](README.md) · [RoboPhysics quickstart](../README.md#install-and-run)

For velocity weakening, set e.g. `Surface(.8, kinetic=.45, transition=.02)`.
Each surface interpolates from sliding to static friction with weight
exp(−(s/transition)²) using pre-solve tangential speed s in m/s. The two
coefficients combine geometrically. This is a speed-dependent Coulomb
approximation without bristle memory. A suction cup can also seal on
spheres if both extrema of rim distance fit within radial tolerance and
the whole rim projects onto the facing hemisphere. Pressure limits the
normal force. No vacuum leakage or lip dynamics are simulated.

### Large groups of free bodies

For 64 or more free bodies the scalar CPU solver counts overlapping swept
intervals along each axis. It can search along the axis with the fewest
candidates, then restore the original contact order before solving.
If even the best axis would require buffering more than 64 candidates
per body on average, the solver streams the original x sweep. The
[dense contact checks](validation.md#dense-contact-checks) exercise both
falling and stationary stacks.

### Repeated sphere impacts within a tick

Set `max_impacts` on a `World` or `rigid.step_bodies` to resolve
successive sphere collisions in time order. For example, a ball traveling
20 m/s crosses this channel twice in one 50 ms tick.

```python
from robophysics import World
from robophysics.rigid import Body
from robophysics.scene import Fixed, StaticScene
from robophysics.sensors import contact_events
from robophysics.surfaces import ContactPair, pair_key

ball = Body(1, [0, 0, 0], radius=0.05)
ball.velocity[0] = 20
walls = [Fixed([x, 0, 0], half_extents=[0.01, 0.2, 0.2]) for x in (-0.31, 0.31)]
pairs = {pair_key("body.0", f"fixed.{i}"): ContactPair(0, restitution=1)
         for i in range(2)}
world = World(dt=0.05, bodies=[ball], gravity=[0, 0, 0], scene=StaticScene(walls),
              surfaces=pairs, max_impacts=8)
world.step()
print([event["time_s"] for event in contact_events(world)])  # 0.0125, 0.0375
```

The solver applies external loads once at the beginning of each substep,
then sweeps along straight paths. It advances to the first impact, applies
normal and friction impulses, and sweeps again with updated velocities.
Equal-time events use sequential pair impulses in deterministic order.
This approximation can depend on pair order in a simultaneous collision.

The event solver supports initially separated or touching free spheres,
a floor and fixed boxes or spheres. It excludes compliance, rolling
resistance, meshes, robots, moving fixtures and coupled materials.
Use the iterative solver for persistent resting stacks.
The budget applies per substep. Exceeding it raises `FloatingPointError`
and rolls back the call. Scalar `World.step_adaptive()` can retry with shorter intervals.
It retains all events in the accepted tick and checks the distance traveled
through rebounds against `max_travel`. Each `Impact.time_offset` is measured
in seconds from the tick start.

Pass this same world to `WorldBatch` to follow independent sequences on
CPU or CUDA. For example, after the channel example above, the second
tick has impacts at 0.0625 and 0.0875 s.

```python
from robophysics.world_batch import WorldBatch

batch = WorldBatch(world, 16, device="cpu")
batch.step()
print([event["time_s"] for event in contact_events(batch, lane=0)])
```

CUDA graph replay uses a fixed number of sweeps. Each lane independently
selects its earliest impact at every sweep. A lane exceeding the budget
raises `BatchFailure` and rolls back the whole batch. Batched event steps
have no iterative contact residual or automatic timestep subdivision.
Storage scales with the number of possible pairs times `max_impacts` per
world. For large sphere populations with sparse contacts, the
[CUDA sphere grid](cuda.md#sparse-sphere-contacts) uses speculative contacts.

### Continuous sphere queries

`scene.sweep_sphere(center, radius, displacement)` checks the entire
straight-line path against fixed spheres, oriented boxes and triangle
faces, edges and vertices. It returns the earliest fraction in [0,1],
shape index and outward normal, or None. Set `continuous=True` on World, step_scene or step_bodies to use the
impact tangent plane for speculative sphere contacts against translating
primitives. The flag also works with CPU and CUDA WorldBatch. This avoids
false stops on glancing misses.

For an isolated rigid sphere hitting the floor, a fixed box or sphere, or
another free sphere, the solver splits travel at the impact time. It advances
to contact with the incoming velocity and uses the solved velocity for the
remaining time. The contact point is reported at impact. This applies to
frictionless hits and head-on hits without spin, using the step's velocity
after external forces. Sliding friction, rolling resistance, compliance,
continuum coupling and simultaneous contacts retain the speculative solve.
A step still solves one set of impulses. Rotating geometry, mesh pairs in WorldBatch and subsequent impacts
within a step have no continuous collision guarantee.
