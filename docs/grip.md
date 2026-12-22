# Can a fixed gap hold a relaxing pad?

[Watch the two grasps side by side](https://raw.githubusercontent.com/RoboGoGoGo/RoboPhysics/main/docs/videos/forcehold.mp4).
[Try the grasp in Studio](http://localhost:8767/scene/forcehold) or open
`forcehold.html` in the [offline bundle](https://raw.githubusercontent.com/RoboGoGoGo/RoboPhysics/main/docs/replays.zip).
Choose **Hold a fixed gap** and compare **Mean load per jaw** with
**Bottom clearance**.

![The gripper lifting a deformable pad with a force controller](studio-grip.png)

Two flat jaws squeeze a 50 mm cube on a pedestal. Both trials close the
gap by 1.1 mm over 40 ms. At that point the load is 1.99 N per jaw.
The carriage waits 80 ms, rises 40 mm over 220 ms, then holds for 80 ms.

- At a fixed 48.90 mm gap the load decays to 0.87 N. The carriage moves
  upward but the pad stays on the pedestal.
- Force feedback closes the gap to 47.00 mm. The final load is 2.42 N
  per jaw and the bottom of the pad clears the pedestal by 37.88 mm.

The feedback law reads the previous 10 ms average of the two normal
forces. It multiplies the difference between a 2.5 N target and that
reading by 16 mm/(N s) to command the total closing speed. Travel is
limited to 5 mm and speed to 40 mm/s. Setting the gain to zero keeps the
initial squeeze. There is no attachment between the pad and gripper.

## What transfers across contact conditions?

We kept those controls fixed while changing the pad and the friction
coefficient μ. Each cell shows final clearance in mm with **fixed gap /
feedback**. A successful trial maintains at least 35 mm clearance at all
seven samples from 360 to 420 ms. Feedback succeeded in 10 of 15 cases.
The fixed gap succeeded in 3 of 15.

| Pad | μ = 0.18 | μ = 0.38 | μ = 0.60 |
| --- | ---: | ---: | ---: |
| Elastic | 0 / 0 | 39.27 / 39.22 | 39.50 / 39.51 |
| 15 ms relaxation | 0 / 0 | 0 / 37.45 | 0 / 38.71 |
| 45 ms relaxation | 0 / 0 | 0 / 37.88 | 0 / 38.84 |
| 180 ms relaxation | 0 / 0 | 0 / 38.79 | 39.15 / 39.23 |
| Softer equilibrium, 45 ms | 0 / 0 | 0 / 35.58 | 0 / 38.50 |

All five pads have the same density and initial shear and bulk moduli of
15 and 35 kPa. The three relaxation times use equilibrium values of 5
and 14 kPa. The softer pad uses 3 and 8 kPa. The elastic control retains
its initial stiffness.

At μ = 0.18, the combined friction limit at the commanded force is
2 × 0.18 × 2.5 = 0.90 N. The pad weighs 1.04 N. Perfectly tracking
that target would still leave too little upward force to balance gravity.
The failure separates a force-control problem from a contact limit.

## Numerical checks and limits

In the nominal case with feedback, final clearance was 37.70, 37.88 and
37.94 mm at two, four and six cells across the cube. Halving the timestep
at four cells changed the clearance by less than 0.01 mm. The model uses
prescribed plane motion, Coulomb friction and a frictionless horizontal
support. The jaws have no drivetrain inertia, force noise or motor delay.
The setup and parameters are illustrative. The separate
[measurement study](relaxation.md) tests a scalar relaxation law on much
longer time scales.

Run `python -m benchmarks.force_hold` to reproduce the [recorded trials](grip-study.json).
The [solver and controller](../robophysics/visco_trials.py) also expose
gap, jaw force, upward support, material loss and stress at each sample.
