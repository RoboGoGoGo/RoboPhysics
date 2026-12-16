# Functional physics

A `Machine` combines components around shared physical state. A motor reads
shaft speed and applies torque to the same hinge. A pump takes power from that
hinge, so the circuit draws more current under load. All public component
classes below are available from `robophysics.functional`.

## Run the examples

Run `python -m robophysics.functional_examples` to print measurements as JSON.
The examples change the input or an initial condition and repeat the same
simulation. These example numbers are simulation checks with illustrative parameters.
They have no calibration against physical hardware.

| Machine | Input and response | Control run |
| --- | --- | --- |
| Spring-loaded door | With 1 N on the release and 1 N m on the door, it opens 0.808 rad in 0.5 s and relatches after release | The same door torque gives zero opening with a 0.2 N press or the lock engaged |
| Powered dispenser | A 1 N press delivers 87.6 mL in 1 s. The loaded shaft reaches 55.3 rad/s | A closed line lets the shaft reach 62.5 rad/s. The blocked, weak and unpowered trials deliver zero |
| Faucet and scale | Turning the tap with 0.02 N m delivers 217.5 mL. After settling, the scale reads 31.14 mm | At 0.005 N m or with empty supply the scale stays at its dry reading of 9.81 mm |
| Thermostat | A 100 C battery gives three cutoffs in 40 s, peaking at 310.09 K | With 5 C remaining, the supply runs out before the first cutoff |

## Connect a physical button

The button below is a sliding fixture. A sphere transfers momentum through
the rigid contact solver. The switch closes when the slider moves 2 mm and
opens again once the spring brings it back to 0.5 mm.

```python
from robophysics.fixture import Fixture
from robophysics.functional import Battery, Circuit, Machine, Spring, Switch, Trigger
from robophysics.rigid import Body
from robophysics.scene import Fixed

key = Fixture([Fixed([0, 0, 0], half_extents=[0.01, 0.05, 0.05])],
              [0.05], [1, 0, 0], [0, 0.01])
pressed = Trigger(key, on=0.002, off=0.0005)
switch = Switch("+", "-", resistance=3, trigger=pressed)
supply = Battery(6, 30, 0.1)
machine = Machine(Spring(key, 100, damping=4), Circuit(supply, switch),
                  fixtures=[key])
ball = Body(0.1, [-0.03, 0, 0], radius=0.02)
ball.velocity[0] = 0.5
for _ in range(300):
    hits = machine.step(0.001, bodies=[ball], gravity=[0, 0, 0])
print(machine.time, key.q, supply.charge)
```

For an articulated robot, call
`q, v, hits = machine.step_scene(arm, q, v, effort, dt, bodies, spheres)`.
It uses the same arm state, sphere probes and optional arguments as
`rigid.step_scene`. Supply fixtures and gears to the machine once. Impact
indices follow the fixture order. Use one stepping function per timestep.

## Build a network

- **Mechanics.** Put each sliding or hinged `Fixture` in `fixtures`.
  `Spring(joint, stiffness, rest, damping)` uses an implicit restoring force.
  `Trigger(sensor, on, off)` activates at or above the upper value and
  resets at or below the lower one. A sensor can be a joint or thermal mass.
  `Latch(joint, release)` holds the lower travel stop. Set `locked=True` to
  ignore releases while shut. An open joint must return before it can latch.
  Put `lead_screw(shaft_index, slider_index, lead)` in `gears` for signed
  metres per revolution. This is an ideal backdrivable transmission.
- **Electrical.** Give each `Circuit` one battery and any number of branches.
  Connect named nodes in series or parallel, using `"+"` and `"-"` for
  the supply. Resistances must be positive, including the source and closed
  switches. Set `switch.closed` for manual control or pass a trigger and
  optionally invert it. `Motor(a, b, resistance, joint, constant)` converts
  current to torque or linear force and speed to back EMF with the same
  signed constant. Charge in coulombs bounds both discharge and regeneration.
  The battery has constant open-circuit voltage. Internal and charge-limiter
  losses contribute to `heat_w`. The DC solve omits inductance and capacitance.
- **Heat.** Pass `thermal=block` to a branch or battery to route losses into
  a `ThermalMass`. Capacity is J/K, temperature is K and persistent external
  power is W. `Conductor(a, b, conductance)` exchanges heat between masses
  or with a fixed bath temperature in K. Conductance is W/K. The coupled
  implicit solve reports `watts` from a to b.
- **Water.** A `Tank` has a constant cross section in m², capacity and
  volume in m³, bottom elevation in m and applied surface gauge pressure
  in Pa. Water density is 1000 kg/m³ and hydraulic gravity is 9.81 m/s²
  along negative z. A slide mount carries water mass, and moves the bottom
  by its vertical displacement. Incoming water moves with the mount.
  Mixing uses volume-weighted temperature. Overflow is optional and
  cumulative `spilled` is in m³. The tank model omits sloshing and jet impulse.
- **Flow.** A `Valve` connects two tanks using their surface pressure and
  elevation difference. The flow magnitude is discharge coefficient times
  open area times `sqrt(2 * abs(dp) / density)`. A handle scales the opening
  by its travel fraction. Set `one_way=True` to block reverse flow. A
  `Pump` adds a check valve and a pressure rise proportional to positive
  shaft speed squared. It draws shaft power equal to pressure rise times
  flow divided by efficiency. This ideal pump draws no power at zero flow.
  Simultaneous transfers share starting inventories and free space. A
  pairwise pressure balance limit reduces overshoot for large steps.

## Stepping and limits

Parts reference each other directly. A circuit includes its branches, a
valve includes its tanks and pump, and connected thermal masses and triggers
are discovered automatically. Include standalone thermal masses or mounted
tanks explicitly. Reuse a trigger across parts as needed.

Controls, back EMF, pump speed, water load and pressures use the beginning
of each step. A crossing during contact takes effect on the next step.
The machine stages component updates, solves the rigid constraints and
then commits the new state. Applied fixture efforts persist. Temporary
spring, motor and pump loads leave the original fixture parameters intact.

Use small timesteps and compare results after halving them. The mechanical
examples use 2 ms. The solver rejects steps where the explicit drive damping
bound times the timestep exceeds the joint inertia. This check alone cannot
guarantee convergence. The component networks use dense CPU solves intended
for small systems. CUDA kernels for other solvers are independent of this API.

## Reliability checks

From a checkout, run the analytical and 100,000-step regression checks
offline with `python -m benchmarks.reliability`. To include measured
temperatures, download the pinned file from the
[APMonitor TCLab single-heater experiment](https://www.apmonitor.com/do/index.php/Main/TCLabA).

```sh
mkdir -p build
curl -fsSL https://www.apmonitor.com/do/uploads/Main/tclab_dyn_data1.txt -o build/tclab_dyn_data1.txt
python -m benchmarks.reliability --tclab build/tclab_dyn_data1.txt
```

The benchmark verifies the data SHA-256. It fits two thermal nodes to
samples 0–199, including a step to 80% heater input. Heat capacities are
normalized, so only rates and input gain are identified. The solver
continues from its own state through the 20% and 50% inputs without
temperature corrections. Across 401 held-out readings, RMS error was
0.652 K and maximum absolute error was 1.462 K. Holding the last training
temperature gave 6.506 K RMS. The regression limits are 1 K RMS and 2 K
peak. This tests extrapolation in time on one device and one trace.
The doors, motors and pumps still need device-specific measurements.

One-second runs gave these absolute errors against analytical solutions.
The check requires each timestep halving to reduce each error by at least
44% and applies absolute limits at the finest step.

| Timestep | Spring (m) | Linear drive (m/s) | Cooling (K) | Tank head (m) |
| --- | ---: | ---: | ---: | ---: |
| 20 ms | 0.01724 | 0.004574 | 0.07541 | 0.0003290 |
| 10 ms | 0.00848 | 0.002281 | 0.03781 | 0.0001644 |
| 5 ms | 0.00420 | 0.001139 | 0.01893 | 0.0000822 |
| 2.5 ms | 0.00209 | 0.000569 | 0.00947 | 0.0000411 |

Over 1,000 simulated seconds at 10 ms, peak battery-plus-heat drift
was 1.85e-10 J or less, peak water mass drift was below 1.5e-14 kg,
and damped spring energy never increased. These are separate inventories
in one machine. External pressure drives water back and forth. The test
does not assert total energy conservation across switches, impacts or
external pressure sources. The solver switches to a heat flux formulation
for very stiff conductors to retain finite heat transfer when temperatures
round to the same value.

[Documentation index](README.md) · [RoboPhysics quickstart](../README.md#install-and-run)
