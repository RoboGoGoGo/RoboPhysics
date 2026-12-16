# Sensors

`SensorSuite` samples a `World` or `WorldBatch` at fixed intervals.
Use the suite to step the environment. Its observations contain just
the measurements you chose. The filling station uses this API for
encoder and load feedback.

```python
from robophysics.fill import make_station
from robophysics.sensors import LoadCell, Pressure, Sensor, SensorSuite, Touch, Wrench

world = make_station()
instruments = SensorSuite(world, {
    "encoder": "arm.q",
    "finger": Wrench("probe.0", origin=(0, 0, 0.4)),
    "handle_N": Touch("tap.handle"),
    "cup_Pa": Pressure("cup.tank"),
    "mass_g": Sensor(LoadCell("platform.spring"), gain=1000 / 9.81,
                     noise=0.1, resolution=0.1, delay=2),
    "current_A": "drive.coil.current",
    "voltage_V": "drive.cell.terminal_voltage",
    "temperature_K": "drive.winding.temperature",
}, stride=5, seed=7)

for _ in range(15):
    sample = instruments.step({"arm.effort": [0.2]})
print(sample["finger"], sample["current_A"])
```

## Measurements

- A string selects a named or numeric observation field, such as
  `"cup.tank.volume"`, `"tank.1.volume"`, `"arm.v"` or `"forces"`.
  Boolean states are measured as 0 and 1.
- `Wrench(target, origin=(0,0,0))` sums contact impulses on the target
  and divides by the physics timestep. It returns three world-axis
  forces in N followed by three moments in N m about a fixed world
  point. It includes contact spin impulse when present. Internal actuator
  forces, gravity and joint reactions are outside this measurement.
- `Touch(target)` sums normal loads in N. With `area` in m² it returns
  average pressure in Pa over the supplied area. This is a lumped pad
  measurement. The solver does not infer a contact area.
- Contact targets include named fixtures and bodies, `probe.0`,
  `fixed.0` and a configured `floor`. Fixture readings aggregate all
  primitives. Contact measurements use the last physics step in each
  sample. Use stride 1 to catch impacts shorter than a sample interval.
- `Pressure(tank)` reads bottom gauge pressure, including the applied
  surface pressure and the water head.
- `LoadCell(spring)` measures the spring deflection along a downward slide
  and subtracts the dry platform's gravity load. The reading is in N.
  Let moving loads settle before inferring mass. Other springs, friction
  and damping can affect that inference.

## Timing, calibration and replay

The initial sample is taken at construction or reset. Each `step` applies
one action for `stride` physics steps and takes a new sample. `period`
gives the interval in seconds and `sample` counts completed intervals.
`observe()` returns detached readings without drawing fresh noise.
The outputs are NumPy arrays, or float64 tensors on a CUDA batch. Each
batch reading has a leading world dimension.

`Sensor(source, gain=..., bias=..., noise=..., resolution=..., limits=...,
delay=...)` applies gain and bias, independent Gaussian noise in output
units, rounding to the nearest resolution, and clipping to (low, high).
Delay is a whole number of samples. The first measurement is held until
the delay buffer fills. For example, stride 5 and a 2 ms timestep with
delay 2 give 20 ms latency. Noise is generated on the CPU from the seed,
channel name and sample number, then copied to CUDA when requested.

Save `instruments.state_dict()` as JSON and call `restore` on a suite
with the same model, batch size, channel definitions, stride and seed.
This restores both the simulation and delayed measurements. Use
`instruments.reset()` to restart the complete suite. Stepping, restoring
or selectively resetting the underlying world separately bypasses the
sampling clock. The suite monitors all lanes together.
