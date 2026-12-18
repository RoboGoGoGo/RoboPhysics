# Reusable physical objects

Use `robophysics.objects` to build editable assemblies. Object constructors
use SI units. Their dimensions, masses, friction, drive constants and heat
capacities are illustrative settings. Tune these for the equipment being
modelled.

```python
from robophysics import objects

release = objects.button(position=(-0.2, 0, 0))
door = objects.door(release=release["pressed"])
cabinet = objects.join(release=release, door=door)
world = cabinet.world(dt=0.002)
push = world.key("release.key", "effort")
pull = world.key("door.panel", "effort")
state = world.step({push: 1.0, pull: 1.0}, steps=250)
print(state[world.key("door.panel", "q")])
```

An assembly owns a set of parts, fixtures, local gears, free bodies and
named component references in `ports`. Access a component before building
the world with `assembly["port"]`. Connections share actual components.
Include the owner of every referenced fixture in the final assembly.
`join` prefixes the names and translates local gear indices, including
for nested assemblies. Construct each physical object once per instance.

`assembly.world(dt=..., arm=..., spheres=...)` copies the full model,
including any bodies, and accepts the usual World options. Each call
creates fresh simulation state. For lower-level use, `assembly.machine()`
returns the original live components in a Machine. Pass its free bodies
separately when using the lower-level rigid APIs.

`world.aliases` lists named paths. `world.key(path, field)` gives a key
for observations and actions on both World and WorldBatch. Existing
numeric keys still work. The named paths participate in the model hash,
so changing those names invalidates old snapshots. Use the earlier
revision for snapshots of the original unnamed filling station.

| Constructor | Named components | Behavior |
| --- | --- | --- |
| `button` | key, spring, pressed | Spring plunger with separate press and release thresholds |
| `door` | panel, spring, optional latch | Hinged panel with optional release trigger |
| `drawer` | panel, spring, optional latch | Sliding front with dry friction |
| `parallel_gripper` | left, right | Geared opposing jaws, positive effort closes |
| `screw_press` | shaft, platen | Backdrivable screw, positive rotation lowers platen |
| `roller_conveyor` | roller_0, roller_1, … | Geared spherical rollers with frictional contact |
| `motor` | shaft, coil, winding, cell, switch | Manual or trigger-driven motor with heat loss |
| `heater` | block, element, cell, switch, hot | Thermostat and heat transfer to ambient |
| `reservoir` | tank | Water storage with optional moving support |
| `scale` | plate, spring | Tared vertical platform with damping |
| `faucet` | handle, opened, valve | Rotary flow control and opening signal |
| `pump` | pump | Adds a shaft-driven pressure source to an existing valve |
| `ball` | body | Free rigid sphere |

## Connected assemblies

Each [assembly factory](../robophysics/assemblies.py) can be used from
Python or as one entry in a JSON scene's `model.objects` list. The paths
below are relative to the entry name. For example, the latched drawer
named `unit` accepts `unit.button.key.effort` and `unit.tray.panel.effort`.

| Factory | Adjust with `params` | Measurements |
| --- | --- | --- |
| `latched_drawer` | travel, friction | `tray.latch.engaged` and `tray.panel.q` |
| `gear_pair` | stiffness | `small.q` equals −2 times `large.q` |
| `balance_beam` | payload | `beam.q` under an offset mass |
| `cooling_fan` | temperature, ambient | `motor.current`, `fan.flow`, `block.temperature` |
| `metered_burner` | fuel, rating | `burner.fuel`, `burner.watts`, `pan.temperature` |
| `cold_box` | temperature, ambient | `door.q`, `pump.watts`, `chamber.temperature` |
| `water_transfer` | pumped, supply, area | `source.volume`, `receiver.volume`, `valve.flow` |

The gear ratio is an ideal constraint. The teeth in Studio are illustrative.
The thermal examples use lumped temperatures, and the fluid examples use
constant-area reservoirs. The example parameters are illustrative and the
short time scales reflect the selected heat capacities. These experiments
have no equipment-specific calibration.

## Connect fluid, electrical and mechanical components

```python
from robophysics import objects

feed = objects.reservoir(elevation=-0.2)
scale = objects.scale()
cup = objects.reservoir(volume=0, mount=scale["plate"])
tap = objects.faucet(feed["tank"], cup["tank"], pivot=(0, 0, 0.4))
drive = objects.motor((-0.3, 0, 0.2), trigger=tap["opened"])
line = objects.pump(drive["shaft"], tap["valve"])
station = objects.join(tap=tap, drive=drive, line=line, scale=scale, cup=cup, feed=feed)
world = station.world(dt=0.002)
state = world.step({world.key("tap.handle", "effort"): 0.1}, steps=500)
print(state[world.key("cup.tank", "volume")] * 1e6, "mL")
```

Calling `pump` installs it on the supplied valve. Include the returned
assembly to expose its named pressure, power and torque readings. The
[robot station](../robophysics/fill.py) drives this same mechanism
through contact. A tank has no collision shell or visible free surface.
The scale plate supplies the cup's sliding support. The roller model
represents individual spherical contacts along a line. The closing tools
have no cutting, fracture or permanent deformation model.

[Documentation index](README.md) · [RoboPhysics quickstart](../README.md#install-and-run)
