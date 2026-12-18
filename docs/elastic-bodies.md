# Elastic bodies under load

How much force does a robot need to squeeze a pad, and how reliably can it
predict where a flexible part will end up? Three checks separate the effects
of material, contact and mesh. The values below come from
[the CPU study](elastic-study.json). Only the separate
[rubber fit](deformable-materials.md#measured-rubber-stress) uses measured
specimen data.

## When the same initial stiffness gives a different grip

Compress a 40 mm cube between smooth, parallel faces. The sides can expand.
The two models have identical density (450 kg/m³), shear modulus (6 kPa),
bulk modulus (10 kPa), Young's modulus (15 kPa) and Poisson ratio (0.25)
at rest. Change only the finite-strain law.

| Shortening | Neo-Hookean force | Blatz–Ko force |
| ---: | ---: | ---: |
| 1% | 0.242 N | 0.245 N |
| 5% | 1.265 N | 1.348 N |
| 10% | 2.679 N | 3.049 N |
| 15% | 4.270 N | 5.219 N |
| 20% | 6.077 N | 8.017 N |
| 25% | 8.147 N | 11.670 N |
| 30% | 10.535 N | 16.514 N |

At 30% shortening the second model needs **57% more force**. Measuring
stiffness at a light touch leaves considerable uncertainty about the load at
a deep squeeze. A test for a grip controller should vary both the material
law and closing distance and retain force versus travel for each attempt.

The [Blatz–Ko model](https://www.sandia.gov/files/sierra/SM_LAME_5_30/main/models/hyperfoam.html)
has a useful independent check. For axial stretch λ and zero lateral
traction the two equal lateral stretches are λ⁻¹ᐟ⁴. The predicted compressive
force is μ A (λ⁻³ − λ⁻¹ᐟ²), with initial face area A. The study checks that
the numerical force agrees to within 0.0001 N.

## Change the attachment, keep the cube

Fix the top and bottom faces to the jaws, preventing sideways motion there.
Compare with free sliding at the same 15% compression. Both cases prescribe
the final separation of the faces. The three other constraints in the
sliding case remove in-plane rigid motion. The solver minimizes stored energy
over the remaining coordinates until the largest residual force component is
below 10 µN. Each axis has eight subdivisions.

| Material | Sliding | Bonded | Volume remaining, sliding | Volume remaining, bonded |
| --- | ---: | ---: | ---: | ---: |
| Rubber, μ = 16 kPa and K = 45 kPa | 12.288 N | 13.519 N | 94.9% | 92.6% |
| Neo-Hookean, μ = 6 kPa and K = 10 kPa | 4.270 N | 4.426 N | 91.8% | 89.7% |
| Blatz–Ko, μ = 6 kPa | 5.219 N | 5.484 N | 92.2% | 90.0% |

The rubber's bonded reaction dropped from 15.025 to 13.519 N as the
mesh went from two to eight cells across. The change from six to eight
cells was about 1%. Over the same last refinement, peak equivalent
stress rose from 9.15 to 10.25 kPa. Corners next to clamps can concentrate
stress. Use the peak to locate concentrations. Failure limits need calibration.
Sliding and bonding bracket two attachment choices. Neither case estimates
a friction coefficient or predicts damage.

## Check the direction of bending

Clamp one end of a 240 × 30 × 30 mm rubber beam and apply 1 mN downward,
spread uniformly over the free end. Use density 750 kg/m³, μ = 16 kPa and
K = 45 kPa. The linearized problem has no gravity or damping. Compare two
ways to divide the **same grid of vertices** into tetrahedra. The diagonal
pattern uses six per cell. The alternating pattern uses five, changing
orientation in adjacent cells. The grid has eight times as many subdivisions
along the beam as it has across the section.

| Cells across | Split | Downward motion | Sideways motion | First two modes |
| ---: | --- | ---: | ---: | ---: |
| 2 | Diagonal | 0.765 mm | 0.144 mm | 0.836, 1.006 Hz |
| 2 | Alternating | 1.070 mm | <0.001 mm | 0.773, 0.773 Hz |
| 4 | Diagonal | 1.229 mm | 0.098 mm | 0.694, 0.751 Hz |
| 4 | Alternating | 1.415 mm | <0.001 mm | 0.672, 0.672 Hz |
| 8 | Diagonal | 1.477 mm | 0.036 mm | 0.650, 0.666 Hz |
| 8 | Alternating | 1.542 mm | <0.001 mm | 0.644, 0.644 Hz |

A square section should give the same bending frequency in either direction.
The diagonal mesh adds a preferred direction. For this symmetric setup,
choose `split="alternating"` with **even** subdivision counts. One cell
across does not restore symmetry. The original diagonal split remains
the default for replay compatibility.

For scale, [Euler–Bernoulli beam theory](https://ocw.mit.edu/courses/2-002-mechanics-and-materials-ii-spring-2004/bc25a56b5a91ad29ca5c7419616686f7_lec2.pdf#page=9)
gives a tip displacement of PL³/(3EI) = 1.591 mm. The
[first bending frequency](https://www.egr.msu.edu/classes/me475/averillr/Labs_2011/Lab7_ModalAnalysis.pdf#page=10)
is approximately 0.636 Hz. These slender-beam approximations provide a
reference. Three-dimensional solids also resolve shear and local clamp
effects, so agreement alone does not establish convergence.

## Reproduce the study

Run from a checkout with the `fast` extra. The full study uses sparse
SciPy factorizations and L-BFGS-B minimization. Use `--quick` for the
two coarser meshes. The report retains the input settings for each case,
modal pairs, support loads, residual forces, energy and stresses.

```sh
OPENBLAS_NUM_THREADS=1 python -m benchmarks.elastic_bodies --output build/elastic-study.json
python -m unittest discover -s tests -p 'test_elastic*.py'
```

Use the rest-state tangent to test several loads on the same part. Forces
are in N, displacements in m and frequencies in Hz.

```python
import numpy as np
from robophysics.elastic import Elastic, SoftBody
from robophysics.linear_elastic import LinearSolid

body = SoftBody.block((0.24, 0.03, 0.03), (32, 4, 4),
                      Elastic(750, 16000, 45000), split="alternating")
body.pinned[:] = body.rest[:, 0] == 0
tip = body.rest[:, 0] == body.rest[:, 0].max()
load = np.zeros_like(body.x)
load[tip, 2] = -0.001 / tip.sum()  # Equal nodal loads for a simple example
model = LinearSolid(body)
u, reaction = model.solve(load)
hz, shapes = model.modes(2)
print(u[tip].mean(0), reaction.sum(0), hz)
```

`LinearSolid` freezes the rest mesh and support mask. It accepts explicit
prescribed displacements on constrained coordinates and returns
mass-normalized modes. It omits finite deformation, pre-stress and contact.
Use `SoftBody.step` for finite-strain dynamics. `body.fields()` returns
per-tetrahedron volume ratio, stored energy per reference volume, Cauchy
stress and von Mises equivalent stress. `body.surface` returns the outward
triangles and their owner cells for mapping these quantities to the skin.
