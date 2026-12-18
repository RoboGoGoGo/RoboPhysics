# How much grip force remains at a fixed compression?

A force reading taken just after closing the jaws can overstate what
remains later. At 25% compression, one material retained **76.3%** of its
five-second stress after three hours. Another retained **98.3%**. If
contact area stays fixed, force falls in the same proportion.

These are compression measurements on material samples. For a robot,
contact area, friction, object motion and actuator compliance also affect
the grip. A controller can measure the actual force during the hold and
adjust the gap. A single fixed correction shared across different materials
would be unreliable in this study.

## Forecasting the last two hours

The [dataset by Ellen Roels, Aleix Costa Cornellà and Joost Brancart](https://doi.org/10.5281/zenodo.14983287)
provides one compression trace per material. The [experimental protocol](https://doi.org/10.1002/aisy.202500699)
describes the loading and three-hour hold. All ten records overshoot
the commanded strain during loading. From 5 to 10,800 seconds, each stays
within 0.002 percentage points of 25% compression. We normalize stress by
the value at five seconds and evaluate only that hold.

Each fit gets 161 log-spaced samples, starting at five seconds. At every
cutoff, only samples available by that time can enter the interpolation.
The four time constants are fixed at 5, 50, 500 and 5,000 seconds. We fit
nonnegative loss fractions w using least squares on retained stress

```text
r(t) = 1 − Σ wᵢ [1 − exp(−(t − 5) / τᵢ)].
```

The forecast uses a [Maxwell solid](deformable-materials.md#stress-relaxation-and-material-loss).
Its axial stress under a fully prescribed deformation follows this same
formula. The benchmark checks both calculations at each of 72 evaluation
times from 3,700 to 10,800 seconds, spaced 100 seconds apart.

| Information available | Mean absolute error in retained stress, percentage points |
| --- | ---: |
| Keep the five-second reading | 6.640 |
| Average the one-hour fits of the other nine materials | 5.867 |
| Fit through one minute | 2.872 |
| Fit through ten minutes | 1.484 |
| Keep the one-hour reading | 0.602 |
| Fit through one hour | 0.085 |

Errors average the 72 absolute differences within each material, then
give every material equal weight. In the transfer comparison, the new
material supplies only the five-second reference stress. The other nine
supply the mean of their fitted fractions. The shared time constants are
the same for all comparisons.

| Material | Measured at 3 h, % | Predicted at 3 h, % | Keep 1 h, error in pp | Fit 1 h, error in pp | Other nine, error in pp |
| --- | ---: | ---: | ---: | ---: | ---: |
| Cheetah | 76.281 | 76.686 | 2.139 | 0.200 | 17.408 |
| Dragon Skin 20 | 95.690 | 95.735 | 0.412 | 0.126 | 2.706 |
| Dragon Skin 30 | 97.427 | 97.185 | 0.240 | 0.083 | 4.524 |
| Ecoflex 00-20 | 96.068 | 96.025 | 0.227 | 0.014 | 3.104 |
| Ecoflex 00-30 | 98.334 | 98.182 | 0.053 | 0.090 | 5.431 |
| Ecoflex 00-50 | 95.316 | 95.411 | 0.319 | 0.037 | 2.416 |
| Filaflex 60A | 81.456 | 81.529 | 1.595 | 0.062 | 12.002 |
| FsCO-BMI689 | 94.100 | 94.440 | 0.564 | 0.110 | 1.383 |
| Mold Max 14NV | 97.231 | 97.180 | 0.274 | 0.029 | 4.383 |
| Mold Star 30 | 98.019 | 97.900 | 0.200 | 0.105 | 5.317 |

The one-hour model beats the last reading in nine cases. For Ecoflex
00-30 the late measurements rise slightly. Positive Maxwell fractions
can only decrease retained stress during a hold.

## Limits of the comparison

This is an exploratory test of a scalar relaxation law on later times
from the same records. It does not establish repeatability across
specimens, rates, temperatures or other loading paths. The single axial
history cannot identify independent shear and bulk responses. To test
the implementation, the equivalent material point fixes lateral stretches
at one and uses a 2:1 bulk-to-shear ratio. It reproduces the fitted axial
curve by construction. The experiment does not measure those constraints
or that ratio. Do not use the equivalent moduli as identified 3D
parameters for a gripper.

## Reproduce

Run from a checkout with the `fast` extra. The [benchmark](../benchmarks/relaxation.py)
checks the archive's SHA-256 digest. The [report](relaxation-study.json)
contains the fitted fractions, reference stresses, evaluation times and
per-material errors. The source data are licensed under
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The figures and
fits here are our analysis of the original measurements.

```sh
mkdir -p build
curl -fsSL 'https://zenodo.org/records/14983287/files/Stress%20relaxation.zip' -o build/relaxation.zip
python -m benchmarks.relaxation build/relaxation.zip --output build/relaxation-study.json
```
