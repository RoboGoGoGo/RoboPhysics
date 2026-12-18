# Dry grains and moving tools

Use `robophysics.grains.Grains` for small batches of dry beads or pellets.
Each sphere has a mass from its density and radius, a center velocity and a
world angular velocity. Contact can transfer spin. This example weighs a
bead after it settles on a platform.

```python
from robophysics.grains import Grains
from robophysics.scene import Fixed

beads = Grains([[0.03, 0, 0.02]], radius=0.01, density=1200)
plate = Fixed([0, 0, -0.01], half_extents=[0.12, 0.12, 0.01])
dt = 0.0001
beads.step(dt, steps=1800, walls=[plate])
load = beads.step(dt, steps=500, walls=[plate])[0]
print(-load[2] / (500 * dt), beads.mass.sum() * 9.81)  # Both about 0.0493 N
```

Pass an array of radii to mix sizes. Positions `x`, velocities `v` and spin
`omega` have one row per bead, in m, m/s and rad/s. Change velocities by
writing into the arrays. Keep initial centers separated. Gravity defaults to
negative Z and there is no implicit floor.

Each wall is a `Fixed` sphere or oriented box. Supply `velocity` with shape
`(len(walls), 3)` to translate them during the call. At the next call,
supply new start poses advanced by `velocity * steps * dt`. The solver
reports the impulse on each wall, with linear components in N s and
angular components in N m s about its moving center. The prescribed wall
motion is independent of these loads.

## Model and resolution

The CPU kernel sorts spheres along X and checks nearby pairs. Contact has
a linear normal spring in N/m and a dashpot specified as a fraction of
critical damping for the pair. The normal force is clamped to zero on
separation. Tangential impulses oppose slip up to the Coulomb limit,
including the velocity from spin. Tool contact uses the geometric mean
of the two friction coefficients. Rolling resistance, cohesion, wear
and nonspherical grains are outside this model.

Use a step at or below `max_dt`, then check results at half the step.
The travel and penetration guards reject large jumps. A rejected call
leaves the previous grain state intact. Inspect `overlap` after each call
for the largest sampled penetration divided by the smaller radius.
Large values indicate a soft contact or poor temporal resolution. Increase
stiffness and reduce the timestep together. Contact ordering matters in
dense packs. Compare bulk mass or load under refinement before interpreting
individual particle trajectories.

[Local tests](../tests/test_grains.py) check elastic contact against the
half-period of a linear spring, conservation of linear and angular momentum,
a moving tool, a load cell and the rolling speed of a uniform sphere.
These check the numerical model. Material parameters still require
calibration for a specific physical medium.
