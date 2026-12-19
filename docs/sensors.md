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

## Contact records

Call `contact_events(world, probe_names=robot.sphere_names)` from
`robophysics.sensors` after each physics tick to record active impacts.
For a batch, supply `lane=0` or another lane index. Each JSON record
contains the end time, both identifiers and names, the world contact
point and normal, and the linear and spin impulses on the receiver.
The other participant receives the opposite impulse. Only the last
tick is available after a multi-step call. Reading CUDA records
transfers data to the host.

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

## Weighing a moving load

When a payload is moving, its support force can differ greatly from its
weight. If the platform and payload each start at rest, use a history of
vertical support forces together with their center-of-mass displacements.
The mass of each must stay fixed, with no unmeasured external vertical
forces besides gravity. Count a bounce or a free-flight interval in the
record, including zero readings when the payload leaves the surface.

```python
from robophysics.sensors import mass_from_motion

# A 100 g load accelerated upward at 1 m/s² for 0.1 s.
mass = mass_from_motion([1.081] * 10, dt=0.01, rise=0.005)
assert abs(mass - 0.1) < 1e-12
```

Each reading is the mean upward support force over `dt` seconds in N,
after subtracting the empty platform's weight. Use the change in payload
height in metres for `rise`. For a moving platform, also pass its mass
in kg as `tare_mass` and its change in height in metres as `tare_rise`.
All displacements are signed and measured from the same reset.

For total time T, integrating the momentum balance twice gives

```text
∫ (T − t) F(t) dt = m (rise + g T² / 2) + tare_mass × tare_rise
```

The integral runs from zero to T. The function assigns each measured
impulse to the midpoint of its interval. It returns kg or `None` if
the payload's departure from free fall is below `min_travel` (5 mm
by default). During free fall the motion gives no mass information.
Align the force and motion timestamps before estimating. Short intervals,
offsets, missing reaction paths and uncertain center positions can bias
the result. The function leaves negative estimates visible for diagnosis.

### Weighing falling water

In [Studio](http://localhost:8767/scene/softscale), water falls 30 mm
onto a rubber pad in a vertical guide. Both start at rest. The pad
deforms and the water rebounds. At 260 ms, the mean force over the last
40 ms divided by gravity suggests 7.34 g for 64 g of water. Including
the motion of both centers of mass gives 64.01 g.

The estimator uses the tared support force every 4 ms, the known pad mass
and the two vertical displacements. Only the evaluation uses the true
water mass. The chart shows **Waiting** until the motion departs from free
fall by 5 mm. When using the CSV or policy state, ignore `estimated_g`
while `observed` is zero. The stored zero is a placeholder.

Run `python -m benchmarks.dynamic_scale` with the `fast` extra to compare
eleven water masses from 8 to 88 g in 8 g increments. Each method observes
the same drop. Errors below are absolute differences from the mass added.

| Method | Mean error (g) | Largest error (g) |
| --- | ---: | ---: |
| Mean force over the final 40 ms divided by gravity | 28.82 | 80.50 |
| Mean force over all 260 ms divided by gravity | 1.46 | 4.35 |
| Force and motion, synchronized | 0.0037 | 0.0078 |
| Force arrives 8 ms late, delay ignored | 3.07 | 5.55 |
| Match delayed force to motion at 252 ms | 0.0035 | 0.0084 |
| Synchronized with synthetic sensor noise | 0.30 | 1.16 |

The last row uses 64 independent draws per drop (704 total, seed 131).
Zero-mean Gaussian noise has a standard deviation of 0.02 N on each
force sample and 1 mm on each displacement. The other rows use the
simulator's exact center positions. The synchronized error tests the
numerical momentum balance. A physical scale would also need to estimate
the center of a splashing liquid and account for any load carried by the
guide or lost with escaping water.

## Sensing materials by touch

A single heated probe can give the same reading on different materials
when their starting temperatures differ. Following the two-temperature
experiment of [Bhattacharjee et al.](https://arxiv.org/abs/2012.02176),
touch two isolated patches with probes that differ only in initial
temperature. Subtract the two temperature drops to cancel the unknown
starting temperature of the object.

```python
from robophysics.sensors import thermal_fraction

b = thermal_fraction([310, 298], [303.889, 294.945], 0.5,
                     depth=0.00015, diffusivity=2.5e-7)
print(b)  # About 1/3
```

For thermal effusivity e = √(conductivity × volumetric heat capacity),
the estimate b is e_object / (e_probe + e_object). It assumes good
contact and a time short enough that distant boundaries have negligible
influence. It returns `None` if the starting contrast attenuated by
diffusion to the sensing depth is below `min_signal` in K.
The [thermal touch study](thermal-touch.md) tests this assumption across
sensor depths, initial temperatures and contact resistances.

## RGB, depth and segmentation

`WorldCamera` renders the current collision geometry through a calibrated
`Pinhole`. It supports robot probes, moving fixture parts, free bodies,
fixed primitives and static triangle meshes. All the primitives of one
fixture share an instance ID.

```python
import numpy as np
from robophysics.camera import Pinhole
from robophysics.fill import make_station
from robophysics.world_camera import WorldCamera

world = make_station()
lens = Pinhole(320, 240, eye=(0.3, -0.6, 0.65), target=(0, 0, 0.23), fovy=52)
camera = WorldCamera(world, lens, colors={"tap.handle": (255, 100, 0)})
world.step({"arm.effort": [0.1]}, steps=35)
frame = camera.render()
handle = frame.instance == camera.instance_id("tap.handle")
print(np.count_nonzero(handle), frame.depth[handle].mean())
```

For a batch, construct the camera with the batch in place of the world
and call `camera.render(lane=0)`. The CPU rasterizer reads only the
selected lane's poses from a CUDA batch. Rendering is on demand and
does not advance physics or the sensor clock. To align a frame with a
measurement, render immediately after the suite steps. Channel delays
and noise apply to the suite's numeric signals.

| Array | Contents |
| --- | --- |
| `frame.rgb` | H × W × 3 uint8 colors with directional shading |
| `frame.depth` | H × W float32 axial depth in metres |
| `frame.instance` | H × W uint16 instance IDs |

Background depth and ID are zero. `camera.instances` maps numeric
component names to positive IDs. Use `camera.instance_id(path)` for an
assembly port. The optional `samples=3` filters color over nine samples
per pixel and keeps the center sample for depth and labels. Use
`lens.unproject` with triples of pixel x, pixel y and positive depth to
recover world positions.

This view represents the geometry used for contact. The robot appears as
its spherical probes. Use finite scene geometry
for a visible floor. The infinite contact plane, water inventories and
electrical components without shapes have no rendered surface.

[Documentation index](README.md) · [RoboPhysics quickstart](../README.md#install-and-run)

## Studio lighting for camera frames

![Same Panda pose and camera, flat lighting on the left and studio lighting on the right](camera-lighting.png)

Use `lighting="studio"` for CPU renders with soft cast shadows, contact
shading, highlights on curved surfaces and a neutral backdrop. Both modes
use the same camera rays and triangle depth test. The backdrop has zero
depth and instance ID. The Panda table has a procedural wood finish.
Existing calls default to `"flat"` so recordings keep their original RGB.

```python
import robophysics

env = robophysics.make("gripper")
frame = env.render(lighting="studio")
```

For a batch, pass the same keyword to `batch.camera(name, height, width)`.
For a custom view, pass it to `Pinhole` and use that lens with
`WorldCamera` or `PandaCamera`. When rendering triangles directly,
`lens.render(..., materials={1: "wood", 5: "metal", 7: "matte"})` selects
finishes by instance ID. The default finish is paint. Wood grain uses
world coordinates and is intended for stationary surfaces.

This mode traces shadow and ambient rays on the CPU. Use the fast extra
for full scenes and allow time for compilation on the first frame.
It is intended for inspecting or exporting frames. Finishes and lighting
are approximations. In particular, the renderer assumes opaque surfaces.
Reproduce the comparison above from the source checkout with

```sh
python -m pip install -e '.[fast]' Pillow
python -m scripts.camera_lighting comparison.png
```

The script asserts equal depth and instance arrays before saving the pair.
