# Run a complete Panda experiment

This optional experiment combines RoboPhysics and RoboPolicy.
For a single robot in Python, start with [the built-in Panda](rigid-manipulation.md#running-the-panda).
The launcher uses Python 3.12 through uv.

Put the two checkouts side by side. Git and uv are sufficient on a CPU
machine. The launcher installs NumPy, SciPy, Numba and Pillow in an isolated
environment. The first run compiles the numerical kernels. RoboPhysics
provides the robot model, dynamics, contact solver and camera. No external
simulator, model download, display server or graphics driver is required.

```sh
git clone https://github.com/RoboGoGoGo/RoboPhysics.git robophysics
git clone https://github.com/RoboGoGoGo/RoboPolicy.git robopolicy
cd robophysics
uv run --script scripts/panda_pipeline.py run runs/choice --two-packages --compliant-pads --seed 9250 --train-layouts 8 --test-layouts 8 --size 96 --workers 6 --replay-workers 8
```

For collection and replay alone, the `collect` and `audit` commands use
only the RoboPhysics checkout. The `robophysics.panda_trials` module and
its tests were adapted from the [RoboScenario collector](https://github.com/RoboGoGoGo/RoboScenario/blob/319bbc30ab2cda8ccfc8595244180924720657c9/src/roboscenario/panda_physics.py)
under Apache 2.0. The manifest format is unchanged so existing recordings
can be audited.

Open `runs/choice/evaluation/review.html` locally for synchronized frames
and force traces. See `summary.json` and `evaluation/report.json` for
trial outcomes. Each layout has four transfers, a keep-still command and
a deliberately weak grip. Package and destination colors swap sides
independently. Scoring checks lift, support, release and settled placement.
Moving the unrequested package by 1 mm, rotating it by 2 degrees or applying
0.05 N of contact force to it also fails the trial.

RoboPhysics replays the controls and checks states, efforts, forces, RGB,
depth and instance IDs. RoboPolicy fits trajectories on successful training
episodes using fixed color segmentation and the initial RGB frame. Joint
feedback tracks the predicted commands. The policy accepts five exact
instructions and cannot replan after a slip. A per-instruction average
provides an image-blind baseline.

The command above produced 80 successful recordings and 16 failed weak
grips. All 96 replayed. The fit used 40 training episodes. On eight held-out
layouts the RGB policy completed 32/32 transfers and the baseline completed
0/32. Both passed 8/8 keep-still checks. This evaluates a fixed camera and
package family in simulation. Physical pad parameters still need calibration.

Omit `--two-packages` for one package and three instructions. Omit
`--compliant-pads` for rigid pads. Collection and replay use independent CPU
processes, each defaulting to one worker. Use `--resume` with identical
settings after interruption. Start a new directory for a different camera
or contact model. Legacy RGB-only collections support dynamics replay and
offline review.

```sh
uv run --script scripts/panda_pipeline.py audit runs/choice/episodes --replay
uv run --script scripts/panda_pipeline.py verify runs/choice --factor 2 --workers 4
uv run --script scripts/panda_pipeline.py train runs/choice/episodes runs/second.json
uv run --script scripts/panda_pipeline.py evaluate runs/choice/episodes runs/second.json runs/second-eval
uv run --script scripts/panda_pipeline.py review runs/choice/episodes runs/second-eval runs/second.html
```

## Evaluate a checkpoint in a room

Train with full arm contacts and finite finger patches. Supply a numeric
RoboScenario room snapshot and a base pose in metres and radians. Choose
the base height so that the intended work surface is 0.36 m above it.
The commands below use a living-room snapshot and a table at z = 0.618 m.
Room snapshots are separate inputs and are not included in the wheel.

```sh
uv run --script scripts/panda_pipeline.py run runs/links --two-packages --link-collisions --finite-pads --seed 9900 --train-layouts 8 --test-layouts 4 --size 96 --workers 8 --replay-workers 8
uv run --script scripts/panda_pipeline.py room runs/links path/to/native.npz runs/edge --origin 2.17 -1.485 0.258 --approximate --seed 10100 --layouts 4 --workers 8 --save-traces
uv run --script scripts/panda_pipeline.py room runs/links path/to/native.npz runs/edge --origin 2.17 -1.485 0.258 --approximate --seed 10100 --layouts 4 --workers 8 --verify
```

The room command removes the implicit plane and uses the same fixed
geometry for contact and sensing. Use `--yaw` for a rotated base.
`--approximate` allows bounding boxes for unsupported shapes. Movable
fixtures are omitted unless `--freeze` is requested. Each layout has new
seeds, paired starting states and three controllers. The third controller
checks the initial depth image at the RGB policy's predicted release,
using the known work height and a 32 × 44 mm package footprint. It holds
position on refusal. Only the evaluator reads fixture IDs and raycasts.

On four layouts per setup with the same checkpoint and seeds, the RGB
policy placed 16/16 packages on each of a bedroom desk, laundry counter
and centered living-room table. Moving the base 235 mm along the table
put eight targets beyond its edge. RGB placed 8/16 and dropped eight.
The depth check retained the eight successes and refused eight, with
zero drops and no refusals on the centered setups. The image-blind mean
placed 0/16 in each setup. This tests repeated layouts with synthetic
goal colors and ideal depth. It does not test hardware transfer.

`report.json` retains failures, refusals, maximum downward displacement
and checksums. Verification repeats prediction, simulation and rendering
and checks every recorded array. Use the same numerical environment for
exact comparisons.

## Timestep sensitivity

On `run` or `collect`, choose `--physics-hz 500` (default), `1000` or
`2000`. The camera and Cartesian setpoints stay at 25 Hz. Joint feedback
and contact impulses update on every physics step. Changing frequency
requires a new collection directory.

`verify` reproduces held-out actions from the checkpoint and a fresh camera
frame, checks all state and sensor channels, then runs the same commands
with two or four times as many physics steps. It writes
`evaluation/refinement-2x.json` or `evaluation/refinement-4x.json`. Check
position, rotation and pad load differences even when task results agree.
For the two-package run above all 80 verdicts agreed at 500 and 1000 Hz,
with a maximum position difference of 0.38 mm. A separate single-package
run (seed 9600, rigid pads, eight training and four test layouts, 128 px)
had a 40.1 mm difference in a failed baseline placement at 500 versus
2000 Hz. Running the same seed with compliant pads reduced this difference
to 3.9 mm. All 24 action sequences and first images matched across the
following runs. Each cell shows the largest package position difference
over time and across 12 trials per controller.

| Contact model | Physics rates (Hz) | Image-blind mean | RGB policy |
| --- | ---: | ---: | ---: |
| Rigid | 500 and 2000 | 40.09 mm | 0.61 mm |
| Rigid | 1000 and 2000 | 33.84 mm | 0.26 mm |
| Compliant | 500 and 2000 | 3.88 mm | 0.52 mm |

All verdicts matched within each row. Peak changes in the RGB policy's
40 ms mean finger loads increased from 0.62 N to 1.93 N with compliance
at 500 versus 2000 Hz. These checks quantify numerical sensitivity within
RoboPhysics. A smaller position difference does not establish physical
accuracy or justify using the predicted forces as hardware labels.

## Native camera

```python
from robophysics.panda import Panda
from robophysics.panda_camera import PandaCamera

env = Panda()
obs = env.reset(xy=(0.31, 0.0))
sensor = PandaCamera(env, size=256)
sensor.configure({"blue": (0.29, 0.1), "orange": (0.33, -0.1)})
rgb, depth, instance = sensor.capture(obs)
```

Configure geometry after each reset. Joint and payload poses come from
the supplied observation. The procedural robot surfaces approximate the
link shapes. Shading and projected table shadows affect RGB only.
`robophysics.camera.Pinhole` also accepts indexed world-space triangles,
per-face colors and instance IDs. Pixel centers have integer coordinates.
Depth is optical-axis distance in metres. Zero denotes background for depth
and IDs. Use `sensor.camera.unproject` on (x, y, depth) triples to recover
world coordinates. With `samples=3` RGB averages nine rays, while depth and
labels retain the center ray.

With `sensor.configure(targets, virtual_targets=True)`, goal squares are
RGB overlays. This is the mode used for room transfers. Depth and
instance IDs still describe the surfaces behind them. To check a proposed
placement, pass axial depth, bottom-face center and horizontal half extents
to `sensor.camera.check_support(depth, (0.31, 0.1, 0.36), (0.016, 0.022))`.
The camera projects the footprint and checks the observed heights against
a 3 mm tolerance. A lower surface, occlusion or missing depth can rule out
a proposal. A clear result cannot detect subpixel gaps, establish material
strength or guarantee stability after release.

[Documentation index](README.md) · [RoboPhysics quickstart](../README.md#install-and-run)
