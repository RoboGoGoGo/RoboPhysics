# When can a robot distinguish materials by touch?

A simulated 310 K fingertip reads 303.889 K on one sample and 303.888 K
on another after half a second. The first material started at 286 K,
the second at 300 K. A second tip starting at 298 K reads 294.945 K
and 299.222 K. The first tip alone gives almost no separation.

This experiment builds on the [two-temperature contact model of
Bhattacharjee et al.](https://arxiv.org/abs/2012.02176). All readings
below come from independent [finite volume simulations](conduction.md).
The study asks how far the model transfers when the contact is imperfect.

## Reproduce

Run `python -m benchmarks.thermal_touch` with the `fast` extra. Each row
reports correct predictions out of 2,688 for one probe design. The table
pools the two designs. Each percentage covers 42 distinct physical cases
and 128 independent sensor noise draws per case. Comparisons use identical
noise across resistance settings. This measures a closed set of three
synthetic materials. It does not establish accuracy on a physical robot.

- Sample conductivity and volumetric heat capacity pairs in SI units are
  (0.16, 1,000,000), (1, 1,440,000) and (4, 2,560,000). Each sample
  starts between 284 and 308 K at 4 K intervals.
- The tips start at 310 K and 298 K. One design uses
  (0.4, 1,600,000) with 0.15 mm depth and the other uses
  (0.72, 2,000,000) with 0.25 mm depth. The sensing sites are independent
  1 cm² contacts. Probe and object thicknesses are 5 and 10 mm.
- The solver uses 50 µm cells, 1 ms steps and insulated outer faces.
  Add independent 0.05 K Gaussian noise to each reading, seed 517.
  The estimator knows the initial probe temperatures and the possible
  material properties. It has no access to actual sample temperature,
  contact resistance or material identity.

## Results

The first two columns of scores use the reading at 500 ms. A single
probe assumes the object starts at 296 K. The pair uses
[`thermal_fraction`](sensors.md#sensing-materials-by-touch). Both choose the
nearest of the three known fractions. The last two columns use **the same
two probes at 100 and 500 ms**. One assumes perfect contact and the other
fits a shared resistance. R values are in 10⁻⁴ m² K/W, warm tip first.

| R pair | One probe | Two probes | Two times, R = 0 | Two times, fitted R |
| --- | ---: | ---: | ---: | ---: |
| 0, 0 | 47.62% | 100% | 100% | 100% |
| 1, 1 | 50.45% | 100% | 100% | 100% |
| 5, 5 | 49.70% | 47.45% | 33.33% | 98.75% |
| 4, 6 | 52.51% | 60.19% | 48.31% | 99.29% |
| 6, 4 | 47.84% | 39.96% | 33.33% | 96.95% |
| 1, 9 | 50.45% | 74.39% | 67.62% | 85.79% |
| 9, 1 | 49.20% | 44.42% | 38.24% | 63.76% |

More readings alone can hurt when the contact assumption is wrong.
With equal resistance at 5 × 10⁻⁴, fitting the resistance recovers
5,309 of 5,376 labels. When only the warm tip has high resistance, a
shared value cannot describe both patches. Reversing the tips changes
the error even though the average resistance stays fixed.

## Model and numerical check

Write e for probe effusivity, b for the object's fraction of combined
effusivity, d for depth and a for probe diffusivity. In the Laplace
domain the two half spaces add resistances 1/(e √s) and
1/(e_object √s) in series with R. This gives the transform of the
normalized probe temperature drop

```text
D(s) = b exp(−d √(s/a)) / (s (1 + R e b √s))
```

Using the [semi-infinite conduction solution](https://me313.cankaya.edu.tr/uploads/files/CH%205%20Transient%20conduction%20notes.pdf#page=15)
with z = d / (2 √(a t)), the response at time t is

```text
D(t) = b [erfc(z) − exp(−z²) erfcx(z + √t / (R e b))]
```

At R = 0 the second term vanishes. Subtract the second tip's drop from
the first. The [comparison](../benchmarks/thermal_touch.py) fits 12 K × D(t)
to this signal by least squares over both times. Candidate resistances run from 0 to
0.000806 m² K/W in steps of 0.000013. The nonzero matched cases fall
between candidates. With a 296 K object and 310 K probe, the largest
absolute difference between the finite volume and half-space solutions
across the three equal resistance settings, both sensors, all materials
and both times is below 0.016 K. Halving the cell size and timestep reduces
it to less than 0.008 K.
