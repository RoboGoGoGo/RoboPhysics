# Fluid simulation

Run the benchmark commands from a [source checkout](../CONTRIBUTING.md#local-setup).
For pipes, pumps and tanks, see [functional physics](functional.md#build-a-network).
For CUDA implementations, see the [GPU guide](cuda.md).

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

### Controlling transfer damping

The default `residual_time=0` uses the original affine transfer.
Each grid round trip smooths unresolved velocity differences. At a fixed
grid spacing, cutting the step in half doubles the number of these
transfers per second. A positive `residual_time` in seconds keeps some
of the motion lost on each round trip. This option is available on CPU
and in `CudaLiquid`.

For the [APIC method](https://www.math.ucla.edu/~cffjiang/research/apic/paper.pdf),
each particle carries a velocity and an affine gradient. Let `P` contain
both fields, `S(P)` denote the unforced grid velocity, `U` the grid
velocity after all forces and constraints, and `G` the interpolation of
both fields to the particles at the old positions. This implementation
adds a decaying residual to the usual update.

```text
a = exp(-dt / residual_time)
P_next = G(U) + a * (P - G(S(P)))
```

This preserves the entire grid impulse. Retaining both fields includes
the affine spin in the angular momentum balance. The residual time is
a numerical parameter. Longer times allow more unresolved motion and
can increase noise. Keep the acoustic, viscosity and volume checks and
test spatial and temporal refinement separately.

`python -m benchmarks.liquid_transfer` starts a sinusoidal shear flow
with 40 mm wavelength, zero viscosity and 10 mm cells. After 10 ms,
the fractions of initial kinetic energy left, including the affine
velocity contribution, were

| Residual time | 200 µs steps | 100 µs steps | 50 µs steps |
| --- | ---: | ---: | ---: |
| 0 | 15.96% | 10.78% | 7.03% |
| 2 ms | 47.64% | 47.04% | 46.74% |
| 5 ms | 70.54% | 70.34% | 70.25% |

Peak linear momentum error across the nine runs was below 7e-17 N s.
The comparison measures numerical damping of a finite block. It does
not supply a measured viscosity or a physical calibration.

### Two-way interaction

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
Interior nodes within one grid spacing of a thin sheet project onto
the nearest covering triangle. To distinguish approach from separation,
the solver uses the mass-weighted center of the particles contributing
to each node. The nearest node can be across the sheet from its water.
Barycentric weights distribute the normal impulse among its vertices.
`sheet.liquid_impulses` records N s per vertex, including loads on pins.
The method uses one pass before sheet strain and bending constraints.
Keep the sheet away from tank walls. It can leak through unresolved folds
or edges. Ambient flow and particle liquid are separate choices.

`python -m benchmarks.wet_sheet` compares a 64 g liquid block hitting an
80 mm square membrane. At eight sheet elements per side, center lift after
20 ms was 10.10, 9.59 and 9.08 mm at four, eight and twelve liquid cells
per block width. Across six grid combinations the peak momentum error
was below 8e-14 N s. Lift remains sensitive to resolution. This is a
conservation and refinement check without measured membrane loads.

`python -m benchmarks.liquid_barrier` fires a 64 g water block at a
pinned panel at 0.75 m/s. It translates the pair together in 1 mm
increments through a 10 mm grid cell and checks both faces at 0°, 30°
and 45°. Over 85 ms, no particle crossed the plane in 60 runs, compared
with 13 leaking cases at revision `c855000`. The support impulse along
the impact direction ranged from 42.98 to 46.21 mN s. The final
momentum residual was below 7e-16 N s. This test uses a 1 kPa tensile
limit and a large panel away from the walls. The finite contact band
can transfer momentum before the particle centers reach the surface.
The grid stores one velocity per node, so it cannot resolve different
streams on opposite sides of the same subcell sheet.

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

### Water and elastic solids

On CPU, pass a `Liquid` to `SoftBody.step` or `contact.step_elastic`. One
call advances all participants. The latter also couples the same water
to an articulated robot's spherical probes. Keep the water points local
to the tank. Use `tank_origin` for the location of the tank's lower
corner in world coordinates. The example sends 64 g of water into the
underside of a free block in zero gravity.

```python
import numpy as np
from robophysics.elastic import Elastic, SoftBody
from robophysics.liquid import Liquid

points = (np.indices((8, 8, 8)).reshape(3, -1).T + 0.5) * 0.005
water = Liquid(points + [0.08, 0.08, 0.05], 0.005**3, (20, 20, 20), 0.01,
               tensile_limit=1000)
water.v[:, 2] = 0.55
pad = SoftBody.block((0.08, 0.08, 0.02), (4, 4, 2), Elastic(900, 7500, 18000),
                     origin=(0.06, 0.06, 0.11), split="alternating")
impulse = np.zeros(3)
for _ in range(440):
    support = pad.step(0.000125, liquid=water, gravity=(0, 0, 0))
    impulse += pad.liquid_impulses.sum(0)
print(impulse[2] * 1000)  # About 14.34 mN s
```

`pad.liquid_impulses` holds the water impulse per vertex, in N s. The
return value and `pad.reaction` give dry contact and support impulses.
A fixed vertex includes the effect of its water load in the force needed
to hold it still. The liquid's `boundary_impulses` records direct loads
on robot probes separately. If the elastic step rejects an inversion,
the staged water update is discarded along with the solid update.

Each water point uses half its nominal spacing as a contact radius.
For the nearest triangle, the solver constrains closing speed using the
remaining gap. Its effective inverse mass sums squared interpolation
weights divided by mass over the 27 grid nodes and three triangle
vertices. Pins have zero mobility. Eight alternating sweeps apply equal
and opposite normal impulses through these same weights. This preserves
the moment of the impulse, including the affine spin in the liquid.
The solver reduces small overlaps over two acoustic cell transit times,
with corrective speed capped at 5% of the numerical sound speed.

Run `python -m benchmarks.wet_elastic` with the `fast` extra. The first
test weighs a 40 mm water column on a 20 mm viscoelastic pad bonded to a
base. At 150 µs per step, the table reports the support load after
subtracting the pad's weight, averaged from 150 to 300 ms. The expected
water weight is 0.62784 N. Clearance is the minimum vertical distance
between the lowest particle center and the highest vertex over the run.

| Cells across water | Mean support | Standard deviation | Minimum clearance |
| ---: | ---: | ---: | ---: |
| 4 | 0.6273 N | 0.0116 N | 2.01 mm |
| 6 | 0.6266 N | 0.0159 N | 1.19 mm |
| 8 | 0.6262 N | 0.0194 N | 0.75 mm |

The second test repeats the impact above at four joint translations
through a grid cell. Contact began at 36.375 ms in all 24 runs. The
initial gap divided by approach speed gives 36.364 ms. Peak momentum
error was below 1.2e-15 N s. The table gives vertical impulse on the pad
at 55 ms, in mN s. The pad has two elements through its thickness.

| Cells across water | 4 × 4 pad | 8 × 8 pad |
| ---: | ---: | ---: |
| 4 | 14.34–14.40 | 14.16–14.20 |
| 6 | 11.93–11.96 | 11.78–11.81 |
| 8 | 10.83–10.86 | 10.59–10.61 |

Impact timing was much less sensitive to grid resolution than the
transmitted load. Refine both meshes and the timestep before interpreting
forces. These checks use simulated materials and an artificial sound
speed of 10 m/s. Start with water outside the solid. The method uses one
closest surface per point, frictionless contact and a separate dry solve.
It can miss tight gaps and rapidly folding surfaces. It omits absorption,
adhesion and surface tension.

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

[Documentation index](README.md) · [RoboPhysics quickstart](../README.md#install-and-run)
