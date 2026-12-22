# Elastic solids, cloth and paper

Run the benchmark commands from a [source checkout](../CONTRIBUTING.md#local-setup).

## Volumetric elastic solids

See [elastic bodies under load](elastic-bodies.md) for the compression
study, stress fields, mesh choices and a static and modal analysis example.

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
Use [World](world.md#mesh-tools-and-supports) for two-way contact with rigid
tools. Permanent crushing is outside this elastic model.

### Tetrahedral fracture

Call `with_fracture(tensile_strength)` to create a separate
breakable body. The strength in Pa can be a scalar or one value per
internal face. The example pulls the two ends of a small specimen apart.

```python
import numpy as np
from robophysics import World
from robophysics.elastic import Elastic, SoftBody

part = SoftBody(
    np.array([[-1, -1, 0], [1, -1, 0], [0, 1, 0], [0, 0, 1], [0, 0, -1]]) * 0.02,
    [[0, 1, 2, 3], [0, 2, 1, 4]],
    Elastic(700, 16000, 45000),
).with_fracture(5.0)
part.v[:, 2] = np.sign(part.x[:, 2]) * 0.1
world = World(dt=0.0001, gravity=(0, 0, 0), materials={"part": part})
out = world.step(steps=5)
print(out["material.part.intact"], out["material.part.traction"])
```

Each tetrahedron owns four corners. `part.fracture.source` maps each
corner to the original vertex. Prescribe forces and pins on the expanded
arrays. Divide a total vertex force among its copies to avoid multiplying
the load. `part.fracture.cells` lists the two elements sharing each face.
The solver ties copies across intact faces by mass-weighted projection.

At the end of each step the solver averages the adjoining Cauchy stresses
and projects the stress onto the current face normal. When normal tension
reaches the strength, the interface releases permanently. The next step
uses both exposed triangles for contact. The traction readout retains the
failure value. Checkpoints preserve breaks and reset restores the initial
connectivity. Disconnected fragments can collide again without friction.
When opposing crack faces are nearly parallel and matching corners
are within 0.01% of the shortest current edge in the normal direction
and 0.1% in the tangential direction, an additional
normal constraint prevents a corner from slipping through the gap between
neighboring triangles. The constraint permits tangential motion and opening.

For [GPU batches](cuda.md#tetrahedral-fracture-on-cuda), pass the same
breakable body to `CudaElastic` or use it in a `CudaMixed` world.

The 5 Pa threshold illustrates failure in a test specimen. Calibrate
strength independently. Cracks follow existing faces and depend on mesh
resolution. The model has no prescribed fracture energy, shear failure
law or self-contact within a partially connected fragment.

### Robot and platen contact

On CPU, use planes for flat tools and `contact.step_elastic` for moving
articulated pads. Here a platen moves down toward a 40 mm cube. It slides
freely along the surface. The floor supports the cube from below.

```python
from robophysics.elastic import Elastic, Plane, SoftBody

cube = SoftBody.block((0.04,) * 3, (4,) * 3, Elastic(750, 16000, 45000),
                      split="alternating")
dt = cube.max_dt / 2
z = 0.04
for _ in range(200):
    plate = Plane((0, 0, z), (0, 0, -1), velocity=(0, 0, -0.04), friction=0)
    cube.step(dt, planes=[plate], floor=0, friction=0)
    z -= 0.04 * dt
print(cube.plane_impulses[:, 2] / dt)  # Upward on tool and downward on floor
```

The plane normal points into the allowed half-space. Supply its start
point and velocity each step. Plane impulses are in N s, in input order
with the optional floor last. Only free nodes respond. Each node's
`reaction` is the net constraint impulse on the solid, including pins.

For an articulated tool, call
`q, v, contacts = contact.step_elastic(arm, q, v, effort, dt, cube, spheres, floor=0)`.
Use the same `Arm` and `contact.Sphere` definitions as for sheet contact.
A spherical pad can contact the interior of a triangle even when all
three vertices miss the pad. The solver distributes impulses by barycentric
weights and applies the opposite impulse through the arm's point Jacobian.
Each contact gives a pad index, a triangle index into `cube.surface[0]`,
a normal pointing away from the pad and the impulse **on the solid**.
The coupled call uses arm gravity for both systems. You can pass joint
limits, dry joint friction, external nodal forces and additional planes.

The step uses a linearized contact normal and projected Coulomb friction.
Start with pad centers outside the solid. Use enough iterations for
simultaneous contacts, small motions relative to the pad and local mesh,
and check convergence. The solver has no continuous impact detection
or general rigid mesh collision. The floor and planes constrain the
solid only. The CUDA integrator supports pins and a floor. The new
plane and arm contact interfaces run on CPU. For a submerged pad or a
water impact, pass `liquid=water` to either CPU interface. See
[water and elastic solids](fluids.md#water-and-elastic-solids) for the
separate water impulse, dry reaction and a load refinement study.

### Stress relaxation and material loss

A soft fingertip can push less hard as time passes at a fixed jaw gap.
Use one or more `Maxwell` branches to add transient stiffness to an
`Elastic` material. The latter sets the fully relaxed response. The
example imposes an instantaneous 10% shortening with the sides confined
and holds every point fixed for 100 ms. The numbers are illustrative.

```python
from robophysics.elastic import Elastic, Maxwell, SoftBody

pad = SoftBody.block((0.04,) * 3, (2,) * 3, Elastic(900, 6000, 16000),
                     branches=(Maxwell(tau=0.05, shear=5000, bulk=8000),))
pad.x[:, 2] *= 0.9
pad.pinned[:] = True
pad.targets[:] = pad.x
initial = pad.energy()
for _ in range(500):
    pad.step(0.0002, gravity=(0, 0, 0))
print(-pad.fields().cauchy[0, 2, 2], "Pa")
print(pad.dissipated, "J")
assert abs(initial - pad.energy() - pad.dissipated) < 1e-12
```

For a long hold, `pad.hold(3600, gravity=(0, 0, 0))` advances one hour
of relaxation directly. It returns the integrated support impulse per
node over that hour. All nodes must be stationary and pinned at their
current positions. If only the faces are pinned, internal motion is still
possible. Keep using `step` in that case. The [ten-material study](relaxation.md)
compares the held stress against compression data for soft robotics.

Each branch adds shear and bulk moduli in Pa and has a positive time
constant `tau` in seconds. For a held strain the extra stress decays
exponentially. A branch retains 36.8% after one time constant. The
[MIT notes on engineering viscoelasticity](https://web.mit.edu/course/3/3.11/www/modules/visco.pdf)
cover the linear Maxwell model. RoboPhysics uses the following material
strain formulation for moderate deformations.

- With deformation gradient F, the Green strain is E = (FᵀF − I)/2.
  Each branch stores a relaxed strain Q per tetrahedron. It evolves as
  dQ/dt = (E − Q)/τ. A rigid rotation leaves E and the history unchanged.
- The recoverable strain R = E − Q gives second Piola stress
  S = 2μ dev(R) + K tr(R) I. The branch contributes F S to first Piola
  stress and ½ R:S to energy per reference volume. Summing all modes with
  the equilibrium law gives the stress and energy in `fields()`.
- The local update integrates the exponential exactly for E varying
  linearly between step endpoints. `dissipated` accumulates the integral of
  R:S/τ over reference volume and time in joules. It excludes contact
  friction, external damping and integration error. Temperature is unchanged.
- `relaxed_strain` has shape (branches, elements, 3, 3). New bodies start
  with zero history. Use `equilibrate()` to initialize an already relaxed
  shape and zero the loss counter. Preserve history and accumulated loss
  alongside position and velocity when restoring a simulation.

`max_dt` uses the sum of the instantaneous moduli. Refine the step
to resolve fast loading and check energy balance in free motion.
`LinearSolid` uses only the relaxed rest stiffness. This quadratic
transient law can lose stability at large compressive strain. It does
not model permanent set, damage or thermal shifts in relaxation time.
The [CUDA implementation](cuda.md) uses the same branch equations.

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

[Documentation index](README.md) · [RoboPhysics quickstart](../README.md#install-and-run)

## Elastic cables

`robophysics.cable.Cable` is a discrete elastic line. Supply rest vertices
in metres, linear mass in kg/m, axial stiffness EA in N, optional bending
stiffness EI in N m² and a collision radius in metres. The constructor
shares each segment's mass equally between its endpoints. To attach a
payload, add its mass to the desired node.

```python
import numpy as np
from robophysics.cable import Cable

line = Cable(np.linspace([0, 0, 0.5], [0, 0, 0.3], 16), density=0.06, axial=30)
line.mass[-1] += 0.05
line.pinned[0] = True
for _ in range(800):
    drag = -30 * line.mass[:, None] * line.v
    impulse = line.step(0.001, forces=drag, iterations=40)
print(-impulse[0, 2] / 0.001, line.strain().mean())
```

The expected support load is 0.60822 N. In static equilibrium the mean
strain is the weight of the payload plus half the cable weight, divided
by EA. Here it is 0.018312. Vary iterations as well as step size to
check constraint error. The support load alone can look accurate while
stretch has yet to converge.

Set `targets` for the driven nodes. The returned impulse acts on the
attachment, including the inertia and weight of its node. Segment
`tension` in N is signed, positive in extension. Both extension and
compression are elastic. The bending term penalizes the difference of
neighboring edge vectors normalized by their rest lengths. This
approximates a straight, slender rod at small axial strain.

Optional `guides` are stationary `scene.Fixed` spheres. The solver projects
the closest point along each segment and records the equal and opposite
`guide_impulses` in N s. An optional horizontal `floor` supports friction
at free nodes. Guides are frictionless. This XPBD model omits twist,
self-contact, continuous collision detection and finite-size payload
contact. Start with separated surfaces and resolve fast motion with small
steps. [Tests](../tests/test_cable.py) cover support reactions, bending,
guide impulses, floor friction and temporal refinement.

## Shared material steps

```sh
python benchmarks/covered_pad.py build/press.csv
```

The [example](../benchmarks/covered_pad.py) drives a URDF probe into
a textile skin attached to a soft pad by 25 vertex stitches. The 500
steps at 0.1 ms produced 1.014 N peak contact load. Columns separate
probe load on each surface, maximum seam load and attachment gap.
The textile carried the direct probe load and transferred it to the pad.

```python
from robophysics.contact import Stitch

q, v, contacts = robot.step_materials(
    q, v, effort, dt, {"film": film, "pad": pad},
    stitches=[Stitch("film", 0, "pad", 12, compliance=1e-5)],
    options={"pad": {"floor": 0.0}},
    liquid=water, tank_origin=(0, 0, 0), iterations=16,
)
```

Choose initially coincident vertices. Zero compliance constrains them
together. Positive values in m/N allow stretch. Attachment impulses in
N s on the first endpoints are in contacts.stitch_impulses, in input
order. Each contacts[name] contains dry probe impulses on that material.
The optional shared particle grid advances once, exchanging momentum with
the robot, sheets and elastic solids before the dry solve. Inspect
water.boundary_impulses and each material's liquid_impulses separately.
All dry contact rows share one robot motion and joint friction budget.
A failed mixed step leaves the material and liquid states unchanged.

This CPU path requires independent joints and spherical probes. Use the
smallest stable timestep across all materials. Unattached deformable
surfaces can pass through one another. The shared solve supplies coupling
through stitches, robot probes and the grid. It excludes general
material-to-material collision, granular and bonded network models.

### Colliding fragments and loose grains

Set `particle_contacts=True` on `robophysics.bonded.BondedMaterial` or in a
task network to enable contact among spherical nodes on CPU and CUDA. Supply
`bonds=[]` for loose grains. Intact edges exclude that pair until fracture.
After fracture the fragments can press and slide against each other without
rebonding. The normal penalty uses contact_stiffness and contact_damping,
and friction limits tangential drag. Inspect `material.particle_impulse`
for net internal contact impulse per node in N s, before pin constraints.
Robot pad forces and floor impulses stay separate.

This model is for small groups with equal mass and radius. It allocates
quadratic pair storage per world, checks a conservative worst-case timestep
and uses translational particles without spin. It supports spherical robot
probes and a plane. Use the separate grain solver for larger bulk studies.
