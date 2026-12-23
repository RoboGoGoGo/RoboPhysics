# CUDA simulation

Use a supported NVIDIA GPU on Linux and install the [CUDA extra](README.md#choose-an-installation).
For robot control with sensors, use [shared tasks](tasks.md) or
[WorldBatch](world.md#batch-functional-worlds-on-cpu-or-cuda).
The specialized solvers below each support a different set of shapes and interactions.
Run the benchmark commands from a [source checkout](../CONTRIBUTING.md#local-setup).

## Particles and soft solids on CUDA

Use `CudaMixed` to copy a scalar world containing one tetrahedral solid
with spherical robot probes, a bonded network or both into independent GPU
lanes. In this example two
particles press on the block while being pulled apart. The last half of
the batch gets a larger pull.

```python
from robophysics import World
from robophysics.bonded import BondedMaterial
from robophysics.cuda_mixed import CudaMixed
from robophysics.elastic import Elastic, SoftBody

block = SoftBody.block(
    (0.04,) * 3, (2,) * 3, Elastic(700, 16000, 45000),
    origin=(-0.02, -0.02, 0), split="alternating",
)
block.pinned[:] = block.x[:, 2] == 0
nodes = BondedMaterial(
    [(-0.006, 0.001, 0.045), (0.006, 0.001, 0.045)], [(0, 1)],
    mass=0.01, radius=0.005, stiffness=100, damping=0.2,
    contact_stiffness=500, contact_damping=1, break_strain=0.001,
    particle_contacts=True,
)
world = World(dt=0.0001, materials={"pad": block}, material=nodes, iterations=8)
batch = CudaMixed(world, 128)
batch.capture()
load = batch.nodes["material.force"]
load[:, :, 2] = -1
load[64:, 0, 0] = -20
load[64:, 1, 0] = 20
for _ in range(4):
    batch.step()
print(batch.nodes["material.intact"].sum().item())
```

`batch.x` and `batch.v` hold the solid vertices. `batch.node_impulses`
records the impulse on each particle from contact with the solid.
Update inputs in place after capture. A failed lane keeps its last
valid state and sets `batch.invalid`. The other lanes continue.

To compare how two loads compress the same block, mount a spherical tool
on a vertical slide. The probe starts just touching the top face. Reuse
the block above and optionally pass `material=nodes` to include particles.

```python
from robophysics.contact import Sphere
from robophysics.experiments import sliders

press = World(
    dt=0.0001, arm=sliders([0], [[0, 0, 1]], [0.1], 0),
    q=[0.045], v=[0.0], spheres=[Sphere(1, (0.005, 0.003, 0), 0.005)],
    materials={"pad": block}, iterations=8,
)
batch = CudaMixed(press, 128)
batch.capture()
batch.effort[:64] = -1.0
batch.effort[64:] = -4.0
for _ in range(64):
    batch.step()
print(batch.q[[0, 64]], batch.probe_impulses[[0, 64], 0] / press.dt)
```

`batch.q`, `batch.v_joint` and `batch.effort` have one column per joint.
`batch.probe_impulses` records the impulse from the solid on each probe
in world coordinates. Dividing by the step duration gives the average
contact force over the last step. Each contact updates the joint motion
seen by the next contact, including the torque from friction.

Each lane uses the scalar order for friction and normal projections.
Candidate storage grows with lanes × (particles + probes) × surface
triangles. Each probe candidate also stores matrices proportional to the
joint count. Use small meshes and check memory before increasing the batch size.
The arm must have a fixed base and take joint efforts directly. This path
excludes floors, sheets, water, free rigid bodies, fixtures, motors,
and extra machine components. The
default precision is float64. Use `precision="float32"` after checking
the effect of rounding near contact and fracture thresholds.

## Parallel robot contacts on CUDA

For multiple articulated robots using spherical collision geometry in one
world, set `contact_capacity` when constructing `WorldBatch`. This selects a
Triton solver that can run independent groups in the same world concurrently.
The example uses the gripper scene from the repository's validation suite.

```python
import numpy as np
from benchmarks.validation.dense import grippers
from robophysics import World
from robophysics.world_batch import WorldBatch

world = World(**grippers(32), warm_start=True)
batch = WorldBatch(world, 32, device="cuda", contact_capacity=64)
state, report = batch.step_adaptive(
    {"arm.effort": np.tile([3., -3.], 32)},
    max_contact_error=1e-5,
    max_iterations=512,
)
print(report.contact_islands, report.contact_count, report.contact_row_updates)
```

The GPU tests sphere distances and predicted normal travel for all configured
pairs. Only candidates that can touch need a solver row. `contact_capacity`
reserves that many rows per lane, including floor contacts. If a lane needs
more space, the batch rolls back the entire call and `BatchFailure` reports
the lane and required count. Increase the capacity when contacts can grow
during an episode. Pair geometry and contact records still use storage
proportional to the number of possible pairs.

For fixed-base trees, the GPU evaluates links at the same depth in
parallel, from parent to child. It assembles the mass matrix and bias
from the link Jacobians, then inverts independent blocks of equal size
together. Free-root models retain the existing base integration.

Each tick groups joints by their first movable ancestor. Active contacts
join those groups and free bodies into islands separately for each lane.
Grippers sharing a payload stay in the same island. A fixed floor never
joins two otherwise separate robots. If the grouping pass cannot confirm
that all active pairs are connected, the solver processes that lane as a
single island. Joint limits, speed limits, dry friction, per-lane dynamics
and persistent contact loads are supported.

In adaptive steps, each island stops at its own error threshold. The report
gives per-lane counts of islands with contacts, active rows and total row
updates. `solver_iterations` is the largest pass count across all groups
and lanes. Fixed steps support CUDA graph replay. See the
[32-gripper validation](validation.md#cuda) for the comparison with scalar
worlds.

This option requires an articulated tree with at most 1,024 velocity
coordinates including six per free body. It supports rigid spherical
probes, free and fixed spheres, an optional floor and default contact laws.
Omit `contact_capacity` for other shapes, custom surface laws, continuous
casts, compliant pads, suction, bilateral constraints, moving fixtures or
coupled materials.

## Batched rigid contact on CUDA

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

## Independent CUDA worlds for spheres, elastic solids and liquids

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
  higher index. Set `force` and `torque` in world coordinates. The default
  stores every pair. Set `pair_capacity` to use the spatial grid described below.
- `CudaElastic` shares the CPU tetrahedral laws, pin targets, nodal
  `forces`, floor friction and reaction impulses. Connectivity and material
  are common to all worlds. For bodies with [Maxwell branches](deformable-materials.md#stress-relaxation-and-material-loss),
  `relaxed_strain` has shape (worlds, branches, elements, 3, 3) and
  `dissipated` has shape (worlds, 1) in joules. Both are per-world
  state and participate in graph capture and failure isolation.
- `CudaLiquid(water, worlds, dt)` in `robophysics.cuda_liquid` takes a
  `Liquid` template. Triton transfers particles to and from dense grids.
  It includes tank walls, pressure, viscosity, optional tension and bed
  drag. State tensors are `x`, `v`, `gradient` and `ratio`.

These batches advance separately. Use the CPU solvers for joint mechanisms
and liquid interactions with other bodies. Update tensor contents in place.
`capture()` records the fixed step on a CUDA graph without advancing.
`step()` raises after freezing an invalid world while valid worlds continue.
With `check=False`, inspect `invalid` before consuming outputs. Floating-point
atomic sums can vary in their last bits.

### Restart selected CUDA worlds

`CudaElastic`, `CudaMixed`, `CudaLiquid` and `CudaSpheres` all support
`reset()` for the whole batch or `reset(indices)` for selected lanes.
Use a list of integer indices or one Boolean per world. A Boolean mask
on the GPU keeps the operation on the device.

```python
batch.step(check=False)
failed = batch.invalid.clone()
batch.reset(failed)
```

Save any failure diagnostics before resetting. The selected lanes return
to the CPU template used at construction, including initial forces, pin
targets, gravity, efforts, material history and damage. Changes you made
after construction, even before capture, have to be reapplied to those
lanes. Other trials keep their state. Reset writes in place, so the
existing graph remains usable. A single copy of the initial state is
shared by all lanes.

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

## CUDA periodic flow

On Linux with a supported NVIDIA GPU, install the optional CUDA dependencies.
The CPU path remains available without PyTorch or Triton.

```sh
python -m pip install -e '.[fast,cuda]'
python -m unittest discover -s tests -p test_cuda_flow.py -v
NUMBA_NUM_THREADS=4 python -m benchmarks.flow --side 96 --steps 100 --backend cpu float64 float32
```

Use `robophysics.cuda_flow.CudaFluid` with the same arguments as [`Fluid`](fluids.md#air-and-liquid).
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

[Documentation index](README.md) · [RoboPhysics quickstart](../README.md#install-and-run)

## Vary physics within a batch

```python
from robophysics.tasks import example
from robophysics.task_config import TaskConfig

task = example("team_lift")
task["kwargs"]["device"] = "cuda"
config = TaskConfig.from_dict(task)
batch, metadata = config.build(3, fused=True, dynamics={
    "body_density": [0.75, 1, 1.25],
    "link_density": [1, 1, 0.9],
    "friction_scale": [0.3, 0.8, 1.2],
})
```

These options also work as WorldBatch keywords on CPU and CUDA. Density
multipliers scale mass and inertia together, preserving initial angular
momentum and leaving motor armature unchanged. Pass positive values per lane
or matrices with one column per free body or articulated link excluding
the world. Link order includes passive base links. Friction multiplies
the combined sliding coefficient and may be zero. Geometry and joint layout
stay fixed. Metadata saves the settings. Rebuild with the same dynamics
before restore. State checkpoints check each lane's model and selective
reset preserves the parameters.

After contact iterations the CPU solver re-solves violated joint stops
in the mass metric. On CUDA use stop_passes for additional fixed sweeps
(default zero). BatchFailure.lanes lists all lanes detected in a failed
transaction. No partial state is committed.

Run `python benchmarks/heterogeneous.py --device cuda --worlds 4096`.
On an RTX A6000, seed 42, 2,048 distinct sets of coefficients each used
both controls. With both pads 1,266 lifts reached the goal. With one
pad open none did. Replaying after reset reproduced final heights within
1e-10 m. One timed pass took 6.31 s for 1,638,400 physics ticks
(259,584 ticks/s or 12,979 control steps/s across all lanes), including
control upload and final height readback. Graph capture, warmup, sensor
processing and rendering are outside this timing.

## Tetrahedral fracture on CUDA

Use [a breakable soft solid](deformable-materials.md#tetrahedral-fracture)
with `CudaElastic` or `CudaMixed`. Each lane has its own damage history.
`batch.fracture.intact` and `batch.fracture.traction` have one column per
internal face. Traction is in Pa. A broken face retains the traction at
failure. `batch.fracture.exposed()` selects the triangles of
`batch.fracture.faces` available for contact on the next step.

Graph capture preserves the initial state. Split corners share motion
until the corresponding face fails. Conflicting targets on pinned copies
invalidate the affected lane. Keep other lanes running with
`batch.step(check=False)` and inspect `batch.invalid` before using results.
In float32, the solid solver carries the part of each vertex displacement
lost to rounding into the next step. It also uses that remainder for
strain calculations. This helps retain slow motion away from the origin.
The contact search still uses rounded vertex positions. Use float64 to
check sensitivity to small gaps and the timing of failure.

The solver sorts swept vertex, edge and triangle bounds along each
lane's widest axis. It removes duplicate vertices and edges tied by
intact faces. Only overlapping bounds on different fragments proceed to
the geometric contact test. Dense overlap can still cost quadratic time.

`batch.fracture.candidate_count` gives the number of feature pairs in
each lane's most recent attempted step, including any over capacity.
The default capacity per world is the larger of 68 and 16 times the
tetrahedron count. A lane that exceeds `batch.fracture.capacity` freezes
at its last valid state. For dense breakage, set `fragment_capacity` on
`CudaElastic` or `CudaMixed` and rerun from the same initial conditions.
Changing this setting requires a new batch and graph.

Run `python -m benchmarks.validation --groups mixed-cuda` to exercise
fragment recontact alongside intact lanes. The test compares corresponding
corners across a cut, checks momentum, and records peak allocated device
memory and throughput. The crack path still depends on the mesh.


## Sparse sphere contacts

For a large scene with local interactions, set a per-world sphere pair
budget. This example places 2,048 spheres in 1,024 pairs.

```python
from robophysics.cuda_spheres import CudaSpheres
from robophysics.rigid import Body

bodies = [Body(0.1, [0.5 * (i // 2) + 0.0625 * (i % 2), 0, 0],
               radius=0.03125) for i in range(2048)]
batch = CudaSpheres(bodies, 2, 0.001, gravity=[0, 0, 0], pair_capacity=1024)
batch.velocity[:, ::2, 0] = 1
batch.step()
print(batch.candidate_count, batch.pair_indices[0, 0], batch.impulse[0, 0])
```

Each tick sorts sphere centers into a grid on the GPU. Cell width includes
the largest diameter and twice the maximum predicted travel in that world.
The solver checks pairs from the same or neighboring cells and orders
active pairs by body index. High speeds or a large radius can increase
candidate counts for the entire world. Fast impacts still use speculative
contacts. Subdivide the timestep for trajectories that need finer resolution.

`candidate_count` includes nearby pairs rejected by the narrow phase.
Exceeding `pair_capacity` latches the affected lane in `invalid` and preserves
its prior state. Increase capacity or reduce the step size before retrying.
A finite floor adds a separate slot per body. In grid mode each impulse has
a corresponding `pair_indices` entry. Body indices start at 1, index 0
denotes the floor, and [0, 0] marks unused slots. Read the indices each
tick because the active set can change. The grid reduces storage to a
linear function of body count and capacity. Impulse updates within each
world still run sequentially.
