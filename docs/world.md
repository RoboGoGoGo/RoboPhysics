# World API

`World(machine, dt=..., bodies=..., arm=..., q=..., v=..., spheres=...)`
owns an independent copy of its inputs. Use a fresh `Machine` or leave
it out for a rigid-body or robot scene. Use a fixed timestep in seconds.
The four factories `make_door`, `make_dispenser`, `make_faucet` and
`make_heater` in `robophysics.functional_examples` return editable
machines. The first three use 0.002 s in the examples, the last uses 0.05 s.

## Actions and observations

Inspect `world.action_keys` and `world.observe()` before stepping. Components
are numbered by type in first-reference order, starting with fixtures and
bodies in the order given, then the parts and their connected components.
Arrays are detached copies. All controls persist until changed or reset.

| Key | Quantity |
| --- | --- |
| `fixture.0.effort` | Applied N or N m |
| `spring.0.rest` | Rest position in m or rad |
| `latch.0.locked`, `switch.0.closed` | Boolean lock or manual switch |
| `thermalmass.0.power` | External heater power in W |
| `tank.0.pressure` | Applied gauge pressure in Pa |
| `valve.0.opening` | Fraction from 0 through 1 |
| `arm.effort` | Vector of joint forces or torques |
| `forces`, `torques` | World-frame arrays of shape (body count, 3) |

`world.step(actions, steps=n)` advances n steps with the given controls and
returns observations. Omit actions to continue. A failed call restores its
starting state and controls. `world.time` is the integer tick count times
the timestep. `world.contacts` gives the final step's impact records.
`world.reset()` restores the original inputs and returns observations.
Automatic switches respond to sensors and have no manual control channel.

For a robot supply an `Arm`, optional initial joint vectors and the same
`Sphere` probes used by `rigid.step_scene`. Observe `arm.q` and `arm.v`.
Rigid options include floor, floor friction, iterations and static scene.
Body-only worlds accept a gravity vector. Arm worlds use model gravity and
accept joint limits, friction loss, slip speed, compliant pads and link
pairs. The full sheet, mesh deformation and particle fluid solvers retain
their own stepping APIs. Use `Tank` for lumped water systems here.

## Reproducible rollouts

Save `world.state_dict()` with `json.dump(..., allow_nan=False)`.
Rebuild the world with the same model and call `world.restore(snapshot)`.
Version `robophysics.world/1` includes an integer tick, persistent inputs,
dynamic state, hysteresis flags and last component readings. The SHA-256
`world.model_id` binds a snapshot to its component graph, fixed physical
parameters, geometry, solver options and timestep. Restore checks version,
model, keys, shapes, numeric bounds and orientation before modifying state.
It clears the last contacts, which have no effect on future steps. The
initial reset target stays unchanged. A checkpoint contains data only and
requires a matching constructor. Keep the source revision and dependency
versions with experiment records.

The stepper uses no random draws. Record external action sequences and
any random seeds used to generate them. Exact replay tests use the same
software, backend and precision. Across devices, math libraries and package
versions compare numerical errors and discrete events explicitly. The model
identifier checks compatibility. It does not authenticate a snapshot.

## Batch functional worlds on CPU or CUDA

A `WorldBatch` starts every lane at the supplied world's current state.
All lanes share fixed parameters and topology. Each input can be a scalar
or one value per lane. Outputs are independent float64 or boolean arrays
on CPU and tensors on CUDA. NumPy is sufficient for CPU. Install the
package's `cuda` extra for GPU use.

```python
import numpy as np
from robophysics.functional_examples import make_dispenser
from robophysics.world import World
from robophysics.world_batch import WorldBatch

world = World(make_dispenser(), dt=0.002)
batch = WorldBatch(world, 4096, device="cpu")
# With device="cuda", call batch.capture() once to replay a CUDA graph.
force = np.arange(4096) % 2
result = batch.step({"fixture.0.effort": force}, steps=500)
print(result["tank.1.volume"][:4] * 1e6)
saved = batch.state_dict()
batch.reset([0, 2])
world.restore(saved[1])
batch.restore(saved)
```

`batch.time` tracks each lane. Selective reset restores only those indices.
State export returns a list of scalar checkpoints accepted by `World.restore`.
Batch restore checks every checkpoint before replacing any state. Use this
to initialize different charges, joint positions or water levels. Export
copies data to the host. Keep it outside the high-frequency stepping loop.
A numerical failure rolls back the whole call, including controls and time.

| Feature | World | WorldBatch |
| --- | --- | --- |
| Slides, hinges, friction, latches, gears and lead screws | Yes | Yes |
| Sensors, water tanks, mounted loads, valves and pumps | Yes | Yes |
| DC circuits | General resistive networks | Independent series paths in parallel across each battery, up to one switch per path |
| Heat | Includes stiff flux solve | Constant conductance matrix with diagonal at most 10,000 times capacity divided by timestep |
| Arms, free bodies, collision probes and static scenes | Yes | Use the scalar API or specialized contact solvers |

Unsupported configurations raise an error during batch construction.
CUDA graph capture records a fixed step without advancing time. It is
optional. Input values, resets and restored state still take effect after
capture. Use the same CUDA device for graph capture and stepping.

### Throughput measurements

Run the following from the source checkout. Add `--worlds 65536 --repeats 3`
for the larger run.

```sh
OPENBLAS_NUM_THREADS=1 python -m benchmarks.worlds
python -m benchmarks.worlds --device cuda
```

Each timed call advances a dispenser for 500 steps with fixed controls.
It includes action ingestion, state backup, output copies on the execution
device and synchronization. Setup, one warmup, graph capture, reset and
host checkpoint export are outside timing. The four input classes are a
weak press, blocked outlet, half opening and full opening. Each is compared
against scalar simulation, and all final lanes are checked against their
class. The samples delivered 0, 0, 47.00 and 87.61 mL respectively.

| Independent worlds | CPU i9-12900K | CUDA RTX A6000 | Timed repetitions |
| ---: | ---: | ---: | ---: |
| 4,096 | 10.41 million | 10.82 million | 5 |
| 65,536 | 5.08 million | 104.73 million | 3 |

Rates are median world-steps per second on this host. One world-step
advances one dispenser by 2 ms. The largest CPU run varied from 3.56 to
6.45 seconds. These measurements describe the contact-free dispenser
with one control update per 500 steps. Different networks, control rates,
hardware and system load can change throughput significantly.
