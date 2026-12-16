# Previous Panda cross-solver results

These runs used the earlier external camera. The seed, code revisions
and dynamics settings below identify historical measurements. Current
native camera images differ. Use fresh collections to evaluate new policies.

## Two packages

With seed 501, RoboScenario `46351b2`, RoboPolicy `bc0c79d` and MuJoCo
3.3.7, all 72 recordings replayed, including 12 failed weak grips.
The model trained on 40 successful episodes. On four other layouts the RGB
policy completed 16/16 transfers and 4/4 keep-still trials. The instruction
mean completed 0/16 and 4/4 respectively. MuJoCo agreed on all 40 verdicts.
The largest difference in package position across the RGB trials was
4.05 mm. These are results for this split and contact geometry.

## Pad sensitivity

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

## Single package

The seed 500 run used RoboScenario `84f8626`, RoboPolicy `0afa273`
and MuJoCo 3.3.7. The collector replayed 48 episodes, including 12 failed
weak-grip controls. The fit used 24 successful recordings from eight
training layouts. Four other layouts were reserved for evaluation.

| Controller | Placement | Keep still | Largest difference in payload position between solvers |
| --- | ---: | ---: | ---: |
| RGB trajectory regression | 8/8 | 4/4 | 5.63 mm |
| Per-instruction average | 0/8 | 4/4 | 22.85 mm |

The reference comparison used matched pairwise friction. Both solvers
gave the same verdicts on these 24 trials. The separate near-threshold
grasp comparison in the README includes a disagreement. This dataset covers
a single package geometry family and fixed camera setup.

[Documentation index](README.md) · [RoboPhysics quickstart](../README.md#install-and-run)
