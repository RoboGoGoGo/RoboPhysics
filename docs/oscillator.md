# Vibrations and inductive drives

A flexible transmission can store energy while its motor is braking.
A load cell on a vibrating mount may show motion long after the input
stops. Use `robophysics.oscillator.Oscillator` to examine these effects
in small linear systems. The CPU solver requires only NumPy.

## A tuned absorber

A 0.5 kg payload on a 200 N/m mount has an undamped natural frequency
of 20 rad/s. Give a 0.1 kg absorber its own 40 N/m spring to match that
frequency. The following calculation uses a 1 N sinusoidal force and
0.8 N s/m damping on the primary mass.

```python
import numpy as np
from robophysics.oscillator import Oscillator, connections

spring = connections(2, [(0, None, 200), (0, 1, 40)])
pair = Oscillator([0.5, 0.1], spring, damping=[0.8, 0])
frequencies, modes = pair.modes()
print(frequencies)
print(abs(pair.response(20 / (2 * np.pi), [1, 0])) * 1000)
```

In steady state at the tuned frequency, the auxiliary mass moves 25 mm
and its spring cancels the drive on the primary mass. The bare mount
would oscillate by 62.5 mm. At 3.98 Hz the result reverses. Adding the
absorber increases primary motion from 8.75 to 49.88 mm. Check the entire
operating range and the auxiliary travel required. A startup transient
will also differ from a steady sinusoid. See the [two-degree-of-freedom
lecture notes](https://www1.aucegypt.edu/faculty/mharafa/MENG%20475/2DOF%20Systems%20Fall%202010.pdf)
for the underlying equations.

## Motor with winding inductance

The two coordinates below are rotor angle and electric charge. Their
rates are angular velocity and current. The same constant converts
current to torque and speed to opposing voltage.

```python
from robophysics.oscillator import Oscillator

motor = Oscillator([0.002, 0.015], damping=[0.001, 2.0],
                   coupling=[[0, -0.1], [0.1, 0]])
for _ in range(1000):
    motor.step(0.001, [0, 5])  # no external torque, 5 V at the winding
print(motor.v)                 # rad/s and A
print(motor.work, motor.energy(), motor.dissipated)
```

After 1 s, input work is 5.38539 J, the spinning rotor and magnetic field
store 1.57522 J, and the winding and bearings dissipate 3.81017 J.
Setting the source to zero leaves a closed circuit. Back EMF can reverse
the current and produce braking torque. An open circuit would require a
different connection.

## Equations and checks

The system solves `M q'' + (D + G) q' + K q = f` for a vector of
displacements, angles or charges. Use SI units. Inputs are forces,
torques or voltages. Each coefficient array accepts a full matrix or
a vector of diagonal entries.

- `mass` is symmetric positive definite. It holds mass, inertia or inductance.
- `stiffness` and `damping` are symmetric positive semidefinite. Electrical
  entries are inverse capacitance and resistance.
- `coupling` is skew-symmetric. It can exchange energy between coordinates.
  Its instantaneous net power is zero.
- `connections(n, links)` assembles spring or damper matrices. Each link
  has two coordinate indices and a nonnegative coefficient. Use `None` for ground.
- `modes()` solves the conservative mass and stiffness problem and returns
  frequencies in Hz with mass-normalized columns. Free modes have zero
  frequency. `response(hz, force)` includes all four matrices. It returns
  complex peak displacements using the positive exponential convention.

`step(dt, force)` returns midpoint rates and updates `q` and `v` in place.
With constant forces per step the implicit midpoint update gives

```text
stored = (vᵀ M v + qᵀ K q) / 2
change in stored = dt (v_midᵀ f - v_midᵀ D v_mid)
```

For nonzero initial conditions, include initial stored energy in the
balance. Even with accurate energy accounting, large steps can distort
phase or miss fast electrical transients. The model assumes constant
coefficients. It omits backlash, saturation, switching arcs and collisions.

Run `python -m benchmarks.oscillator` to reproduce the absorber sweep
and compare the 5 V step against the analytical two-pole motor solution.
The table shows peak absolute errors over the first second.

| Step | Speed error (rad/s) | Current error (A) |
| --- | ---: | ---: |
| 4 ms | 0.008603 | 0.022447 |
| 2 ms | 0.002103 | 0.005487 |
| 1 ms | 0.000523 | 0.001364 |
| 0.5 ms | 0.000131 | 0.000341 |

The largest absolute energy residual across those runs was below
1.1 × 10⁻¹² J. These are checks against linear equations. The example
parameters are illustrative and have no fitted hardware counterpart.
