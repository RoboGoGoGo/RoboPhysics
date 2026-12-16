# Examples with physical components

These examples run with the [base installation](README.md#choose-an-installation).
The optional GPU command requires the CUDA extra.

## Assemble physical objects

Build doors, drawers, grippers, screw presses, conveyors, heaters and
powered fluid systems with [named, reusable objects](objects.md).
Use the same physical connections and action names in individual worlds
and CPU or CUDA batches.

Read [calibrated sensors](sensors.md) for contact forces and torques,
touch, pressure, weight, joint state, voltage, current and temperature.
Sensor checkpoints preserve delayed readings and reproducible noise.
Capture [RGB, depth and instance masks](sensors.md#rgb-depth-and-segmentation)
from a single world or a selected batch lane.

## Run a robot with a powered tap and a scale

A rotary robot pushes a tap handle, starting a battery-powered pump.
The controller uses the measured spring displacement and velocity to
close the tap. Run the same feedback loop with three target volumes on
CPU or CUDA.

```sh
python -m robophysics.fill
python -m robophysics.fill --device cuda
```

The [contact and feedback guide](world.md#robot-contact-and-feedback)
explains the physical model, commands, batch support and accuracy checks.

## Create and replay a world

Use `robophysics.world.World` for fixed-step simulation with actions,
observations and JSON checkpoints. This example operates the same dispenser
twice from a saved state. See the [environment guide](world.md) for
custom models, robots, contacts and the replay contract.

```python
import json
from robophysics.functional_examples import make_dispenser
from robophysics.world import World

world = World(make_dispenser(), dt=0.002)
world.step({"fixture.0.effort": 1.0}, steps=150)
checkpoint = json.dumps(world.state_dict(), allow_nan=False)
result = world.step(steps=350)
print(result["tank.1.volume"] * 1e6, "mL")
world.restore(json.loads(checkpoint))
assert world.step(steps=350) == result
```

Use [WorldBatch](world.md#batch-functional-worlds-on-cpu-or-cuda)
to advance thousands of independent functional machines with per-world
controls on NumPy or CUDA. The [validation guide](functional.md#reliability-checks)
includes timestep refinement, energy and water accounting over 100,000 steps,
and a held-out comparison with recorded heater temperatures.

## Functional physics

Build machines that respond to contact, force, power, temperature and pressure.
The CPU components in `robophysics.functional` work with NumPy alone. Run four
examples from the checkout or an installed wheel with the following command.

```sh
python -m robophysics.functional_examples
```

For example, a thermostat disconnects power when the heater reaches 310 K
and reconnects it once the block cools to 300 K.

```python
from robophysics.functional import (
    Battery, Circuit, Conductor, Machine, Resistor, Switch, ThermalMass, Trigger,
)

block = ThermalMass(capacity=10, temperature=293)
battery = Battery(voltage=12, capacity=100, resistance=0.2)
hot = Trigger(block, on=310, off=300)
contact = Switch("+", "element", 0.1, trigger=hot, inverted=True)
heater = Resistor("element", "-", 3, thermal=block)
machine = Machine(Circuit(battery, contact, heater), Conductor(block, 293, 1))

for _ in range(800):
    machine.step(0.05)
print(block.temperature, battery.charge, contact.closed)
```

The [component guide](functional.md) covers robot contact, springs, latches,
lead screws, DC drives, heat transfer, valves, pumps and water tanks. The
[example machines](../robophysics/functional_examples.py) show how a button can
run a pump and how a filling cup changes a scale reading.

[Documentation index](README.md) · [RoboPhysics quickstart](../README.md#install-and-run)
