# Shared simulation tasks

[Install RoboPhysics](README.md#choose-an-installation) to run these examples.
The package includes a [robot pushing a ball](../robophysics/tasks_data/push.json)
and a [powered filling station](../robophysics/tasks_data/station.json).
You can also [open a door, push a drawer or squeeze a ball](../README.md#run-a-manipulation-episode).
Each JSON file defines a task. Its `kwargs.scene` either describes a physical
model or selects a packaged experiment. Both run directly in Python.

## Record matched robot episodes

Run `python -m scripts.record_robot_trials build/robot-trials.zip` from a
checkout. Choose a new output file for each run. The archive includes
planar and spherical vacuum pickup, a three-finger grasp, coupled jaw
centering, two motorized lifts, a breakable strip and a compliant landing. The two trials in each task share a reset and
differ on one
control channel. The task JSON preserves the instruction, physical
model, camera calibration, action bounds, units and state names.

```python
from io import BytesIO
from zipfile import ZipFile
import numpy as np

with ZipFile("build/robot-trials.zip") as archive:
    with np.load(BytesIO(archive.read("vacuum_pick/default.npz")), allow_pickle=False) as episode:
        images = episode["rgb"][:-1]
        actions = episode["action"]
        next_state = episode["state"][1:]
        print(images.shape, actions.shape, next_state.shape)
```

Add `--variants 3` for three additional randomized pairs per task. This
produces 64 episodes across eight tasks. Variant directories are listed
in manifest.json. Each task.json stores the sampled model and camera.
Robot link mass and inertia vary together by up to 10%, payload mass
by 15%, surface friction by 20% and eye position by 15 mm per coordinate.
Where present, contact or bond stiffness, motor response time and winding
resistance vary by up to 10%. These are illustrative ranges. Check outcome
labels on every rollout since a nominal demonstration can fail on a variant.
Keep privileged `physics.*` arrays out of policy inputs. These fields contain
the complete physics state at each observation for analysis and supervision.

The camera sees physical geometry. Studio also offers illustrative
housings. Each archive has N actions and N+1 observations, including
reset. At index t the policy sees the image and state before action t.
The reward and success flag at t correspond to the resulting frame at
t+1. Use `time_s` to align the frames and contact lists. Each list includes
all loaded contacts from every physics tick since the previous frame,
with individual timestamps. Pass `contact_log=[]` as a named list to
`TaskBatch.step` or `WorldBatch.step` to collect these events. The list
receives one entry per physics tick, grouped by batch lane. This optional
path copies event data to the host. Zero axial depth
and instance ID zero denote the background.

These are demonstration and comparison episodes. Keep paired runs in
the same split to avoid evaluating on a familiar reset. Vary the
physical model and initial conditions before using these tasks to
evaluate generalization.

The [spring button](../robophysics/tasks_data/button.json) puts a spherical
probe against an 18 mm plunger. Compare `record("button")` from
`robophysics.viewer` with `record("button", [[0.4]] * 40)` and
`record("button", [[2.3]] * 40)`. The default 1.2 N input reaches 12 mm.
The lighter input stops near 4 mm. The heavier one closes the switch but
bottoms out at 18 mm and fails the 12 ± 0.5 mm target. Inspect travel,
switch state and touch force separately.

## Material and multi-body experiments

Use `robophysics.make(name)` for one episode or `TaskConfig.build(size=n)`
for independent CPU lanes. The `robophysics.experiment/1` format selects a
fixed solver setup, a camera and a goal. Its deterministic initial conditions
stay the same across seeds. The lower-level `TaskBatch` constructor handles
`robophysics.scene/1` models. For interactive speeds install the `fast` extra
or use `make run` from a checkout.

Compare two inputs with the same starting water column.

```python
from robophysics.task_config import TaskConfig
from robophysics.tasks import example

config = TaskConfig.from_dict(example("dam"))
batch, spec = config.build(size=2)
for step in range(config.max_steps):
    state, reward, success = batch.step([[9.81], [3.0]])
print(state[:, spec["state_names"].index("right_ml")])
```

The water scenes use coarse, weakly compressible APIC particles. Volume
reports reference volume. The first eight water scenes below use
0.512 mL per particle and prescribed tool paths. Inlets add a layer
of nine particles per nozzle at most every 10 ms. Below 0.8 m/s the rate
scales with speed. The center crest samples a 16 mm strip midway between
the nozzles. Reaction force in this group sums
impulse magnitudes over the control interval and divides by its duration.
Studio draws round particles and the RGB, depth and ID cameras use
octahedral proxies.

Fabric uses an XPBD sheet with pinned vertices and no self-contact.
Elastic solids use tetrahedra with clamps, moving planes, floor or robot contact.
Rigid scenes sample contacts at the last physics step of each control
interval. The track and table mark a region of the infinite floor.
These small experiments are intended for comparing controls and sensor
responses at the given resolution.

The first group of examples uses a single control. A short pulse returns to zero
for the rest of the episode.

| Experiment | Control | Example input | Goal |
| --- | --- | --- | --- |
| [dam](../robophysics/tasks_data/dam.json) | gravity | 9.81 m/s² | Collapse the column and move 680 mL into the right half. |
| [slosh](../robophysics/tasks_data/slosh.json) | lateral acceleration | 4 m/s² | Shift the water center to x = 26 cm with lateral acceleration. |
| [jets](../robophysics/tasks_data/jets.json) | jet speed | 1.6 m/s | Aim opposing streams for a 15 cm crest in the center at the final sample. |
| [fountain](../robophysics/tasks_data/fountain.json) | inlet speed | 1.65 m/s | Reach a jet height of 16 cm at the final sample. |
| [paddle](../robophysics/tasks_data/paddle.json) | wave frequency | 2.5 Hz | Sweep the paddle to move 440 mL into the right half. |
| [plunge](../robophysics/tasks_data/plunge.json) | probe speed | 0.55 m/s | Lower the probe to measure a 0.67 N water reaction. |
| [stir](../robophysics/tasks_data/stir.json) | arm speed | 11 rad/s | Spin the water toward 0.013 m²/s of specific angular momentum. |
| [cascade](../robophysics/tasks_data/cascade.json) | stream speed | 1 m/s | Send the stream over two rocks to a mean x of 20 cm. |
| [curtain](../robophysics/tasks_data/curtain.json) | crosswind | 3 m/s | Blow the curtain 18.5 cm away from its resting plane. |
| [hammock](../robophysics/tasks_data/hammock.json) | center load | 0.7 N | Lower the fabric center to 16 cm with a distributed load. |
| [fold](../robophysics/tasks_data/fold.json) | edge speed | 0.86 m/s | Carry the fabric edge across the table to x = 26 cm. |
| [sail](../robophysics/tasks_data/sail.json) | wind | 6 m/s | Bow the sail 67 mm between four fixed corners. |
| [napkin](../robophysics/tasks_data/napkin.json) | lift speed | 0.5 m/s | Lift one corner to raise the mean fabric height to 44 mm. |
| [beam](../robophysics/tasks_data/beam.json) | tip load | 0.6 N | Bend the free end down to a height of 12 cm. |
| [twist](../robophysics/tasks_data/twist.json) | twisting speed | 4 rad/s | Twist the column until its mechanical energy reaches 760 mJ. |
| [foam](../robophysics/tasks_data/foam.json) | compression speed | 0.15 m/s | Compress the foam to a support reaction of 56 N. |
| [stretch](../robophysics/tasks_data/stretch.json) | pull speed | 0.18 m/s | Stretch the bar to a length of 28 cm. |
| [bounce](../robophysics/tasks_data/bounce.json) | downward force | 1.5 N | Rebound from the floor to a top face height of 16 cm at 0.18 s. |
| [dominoes](../robophysics/tasks_data/dominoes.json) | first tile torque | 0.06 N m for 3 steps | Tip all nine tiles past 30° with a pulse on the first. |
| [friction](../robophysics/tasks_data/friction.json) | push per sled | 3.5 N for 2 steps | Slide the smooth sled 44 cm and compare the other two. |
| [bowling](../robophysics/tasks_data/bowling.json) | ball drive | 6 N for 4 steps | Knock all six pins past 30° with the ball. |
| [stack](../robophysics/tasks_data/stack.json) | base pull | 7 N for 1 step | Shift the bottom block 5 cm under the stack. |
| [tumble](../robophysics/tasks_data/tumble.json) | roll torque | 0.003 N m | Turn the spinning block’s local Y axis nearly vertical. |
| [ramp](../robophysics/tasks_data/ramp.json) | uphill brake | 0.2 N | Brake the rolling ball to reach x = 20 cm at 0.64 s. |

### Granular transport

[Grains](grains.md) uses 40 µs contact steps and reports every 20 ms.
A gate, rake or probe follows prescribed motion. Its load is the sum of
the magnitudes of the moving tools' linear impulses over each sample
divided by the interval. Peak load is the largest such reading so far.
Front and rear guards appear as rails so the beads stay visible.
The hopper counts mass below 95 mm. The sieve counts each size below
100 mm, with 74 gold and 25 blue beads in total. On a local CPU run,
halving the contact step changed the fine count from 61 to 64. No blue
beads passed through in either run.

| Experiment | Control | Example input | Goal |
| --- | --- | --- | --- |
| [hopper](../robophysics/tasks_data/hopper.json) | gate speed | 0.14 m/s | Slide the gate to dispense 100 g into the tray. |
| [sieve](../robophysics/tasks_data/sieve.json) | screen amplitude | 12 mm | Screen out 62 small beads. Check for large beads below the bars. |
| [plow](../robophysics/tasks_data/plow.json) | blade speed | 0.34 m/s | Push 216 g of beads past the red mark. |
| [penetration](../robophysics/tasks_data/penetration.json) | probe speed | 0.13 m/s | Press the sphere into the bed for a peak load of 2 N. |
| [avalanche](../robophysics/tasks_data/avalanche.json) | gate lift | 0.45 m/s | Lift the barrier until the leading bead reaches x = 86 mm. |
| [mixer](../robophysics/tasks_data/mixer.json) | rake speed | 0.26 m/s | Move 46 beads across the center with the opposing rakes. |
| [pins](../robophysics/tasks_data/pins.json) | lateral acceleration | 1.45 m/s² | Bias the falling shot to move its center of mass 45 mm to the right. |
| [shaker](../robophysics/tasks_data/shaker.json) | stroke amplitude | 8 mm | Shake the bed to a mean bead height of 65 mm at the final sample. |

### Elastic compression and shear

The paired tests repeat the [elastic body study](elastic-bodies.md) with
four subdivisions per axis. The two sides share the same platen travel.
`squeeze` compares a sliding and a bonded cube. `stiffening` switches
material laws at matched small-strain stiffness. `shear` first compresses
the pad by 15% and then slides a frictional platen at 50 ms. In `buckle`
a 1.5 mm initial lateral offset breaks the column's symmetry.

| Experiment | Control | Example input | Goal |
| --- | --- | --- | --- |
| [squeeze](../robophysics/tasks_data/squeeze.json) | shortening | 15 % | Compress identical rubber cubes until the bonded pad on the right carries 1.66 N more. |
| [stiffening](../robophysics/tasks_data/stiffening.json) | shortening | 30 % | Squeeze rubber on the left and foam on the right for a 6 N difference in load. |
| [shear](../robophysics/tasks_data/shear.json) | slide speed | 0.14 m/s | Slide the loaded platen until it slips 3 mm relative to the top face. |
| [buckle](../robophysics/tasks_data/buckle.json) | closing speed | 0.24 m/s | Close the end plates until the middle bows 32 mm away from the axis. |

### Robot contact with elastic solids

The spherical pads drive finite-mass slides, with equal and opposite
impulses applied to the solid and robot. The carriage in `pinch` waits
80 ms before lifting. The vertical actuator compensates for its own weight.
The finger effort acts on each slide. In the other three tests gravity is
disabled. The striker is driven only during the first 15 ms. The slide
in the two slow loading tests has viscous damping.

**Reaction force** sums normal impulse magnitudes on the driven probe
or right finger over the 10 ms recording interval, divided by the interval.
**Contacts** shows individual pads' resultant forces on the specimen at
the last integration step. The table acts only on the specimen. Housings
and finger shafts illustrate the moving joints. Only the colored spherical
pads participate in tool contact.

| Experiment | Control | Example input | Goal |
| --- | --- | --- | --- |
| [indent](../robophysics/tasks_data/indent.json) | probe force | 2 N | Press the probe 4.2 mm into the foam using a downward force. |
| [flexure](../robophysics/tasks_data/flexure.json) | bending force | 0.65 N | Lower the center probe 4.8 mm as the beam bends over both supports. |
| [strike](../robophysics/tasks_data/strike.json) | drive pulse | 1.8 N | Pulse the striker for 15 ms and rebound at 0.43 m/s. |
| [pinch](../robophysics/tasks_data/pinch.json) | finger force, lift speed | 0.75 N, 0.35 m/s | Lift the foam cube 70 mm clear of the table. Try a weaker grip with the same lift speed. |

### Viscoelasticity

These eight experiments use [Maxwell branches](deformable-materials.md#stress-relaxation-and-material-loss)
with an illustrative relaxation time of 45 ms. The equilibrium shear and
bulk moduli are 5 and 14 kPa. The branch adds 10 and 21 kPa at high rate.
Density is 850 kg/m³. In the paired impact and beam tests, the blue
elastic control has the same instantaneous tangent as the gold relaxing
body. Their finite-strain laws differ. Choose **Stress** to inspect the
total von Mises stress. **Material loss** integrates just the Maxwell
dissipation over all specimens, excluding contact and numerical loss.

| Experiment | Example control | What to inspect |
| --- | --- | --- |
| [forcehold](../robophysics/tasks_data/forcehold.json) | 16 mm/(N s), 2.5 N per jaw | Watch clearance as the jaws lift. The [grip study](grip.md) varies friction and material. |
| [relax](../robophysics/tasks_data/relax.json) | 12% shortening | Hold after 40 ms. The load drops by 4.48 N while the jaws stay still. |
| [creep](../robophysics/tasks_data/creep.json) | 3.5 N tension | A steady downward load stretches a strap by 24 mm. The gold markers show the loaded nodes. |
| [recovery](../robophysics/tasks_data/recovery.json) | 3.5 N for 120 ms | A spring retracts the probe. After another 40 ms a 1.26 mm dent remains even though the contact force has vanished. |
| [hysteresis](../robophysics/tasks_data/hysteresis.json) | 16% shear amplitude | Shear the pad at 5 Hz. Plot shear force against top face travel from the CSV to see the hysteresis loop. |
| [twistrate](../robophysics/tasks_data/twistrate.json) | 40° end rotation | The left rod twists in 50 ms and the right in 200 ms. Compare peak torques at the same commanded angle. |
| [ringdown](../robophysics/tasks_data/ringdown.json) | 0.25 N for 30 ms | Pulse both free tips. Compare how much mechanical energy remains at 520 ms. |
| [rebound](../robophysics/tasks_data/rebound.json) | 0.5 m/s initial downward velocity | Compare the highest bottom clearances after floor contact. Only the first input sets launch speed. |

Gravity acts in the grip and rebound tests. The strap and beam loads are
distributed in proportion to reference face area. In the three experiments
with bonded platens, the force or torque opposes internal stress on the
driven face and excludes platen inertia. Peaks use the 100 Hz samples
except for rebound heights, which use every integration step. The probe's
reported force averages over the 10 ms control interval. Contact arrows
show the final integration step of that interval.

### Cable handling

[Elastic cables](deformable-materials.md#elastic-cables) use 1 ms steps,
30 constraint iterations and 20 ms samples. The gold tube follows the
centerline. Each weight adds a point mass. The guides are smooth, fixed
spheres. The pulley has no bearing friction or rotating inertia.
Only the towline and routing experiments include floor contact. Both
use a friction coefficient of 0.35. The pluck starts at 3.5% prestrain
with gravity off. The pluck and swing controls act during the indicated
initial pulse only.

Highest tension is the largest tensile force at the sample. Peak tension
also includes the intervening steps. Energy includes motion, stretch and
bending. Sum of pin loads adds the magnitudes of the pin reactions averaged
over a control interval. Net upward support measures their signed vertical
resultant on the line. In the loaded sag case these settle to 4.085 N
and 1.207 N respectively. Halving the step changed the final sag from
43.65 to 43.62 mm and the pulley height difference from 83.22 to 83.95 mm.
The vibrating string's peak displacement changed by 0.15 mm but its
final instantaneous position shifted by 3 mm.

| Experiment | Control | Example input | Goal |
| --- | --- | --- | --- |
| [pulley](../robophysics/tasks_data/pulley.json) | extra right load | 0.11 N | Pull down on the right weight until it hangs 84 mm lower than the left. |
| [sag](../robophysics/tasks_data/sag.json) | center load | 0.7 N | Add a downward force to the suspended mass to produce 44 mm of sag. |
| [tow](../robophysics/tasks_data/tow.json) | tow speed | 0.47 m/s | Tow the red load 155 mm across the work surface against friction. |
| [pluck](../robophysics/tasks_data/pluck.json) | pluck force | 0.8 N | Pluck the stretched line for 35 ms. Reach a peak amplitude of 33 mm. |
| [drape](../robophysics/tasks_data/drape.json) | right-end pull | 0.045 N | Drop the cable over two guides. Limit the lowest height of the right weight to 77 mm. |
| [hoist](../robophysics/tasks_data/hoist.json) | lift speed | 0.32 m/s | Raise the payload to a height of 144 mm while the line stretches. |
| [route](../robophysics/tasks_data/route.json) | anchor speed | 0.36 m/s | Drive the clamps past the guide until the center lags 100 mm behind them. |
| [swing](../robophysics/tasks_data/swing.json) | side impulse force | 1.3 N | Push the hanging mass for 50 ms to reach a final offset of 100 mm. |

### Liquid impacts

The 500 Hz replays use eight 250 µs steps per frame. Playback starts
at 0.025×. The launch speed sets the initial velocity of a free block
of water on the first step. The striker instead receives a 10 ms drive
pulse. Only the hanging curtain test uses gravity.

Each [two-way contact](fluids.md#two-way-interaction) changes the motion
of both the water and the target. Net water force is the magnitude of the
average resultant over one sample. Peak force is the largest such sample.
Net water impulse is the magnitude of the accumulated vector. The two
opposing streams exert almost no net force, yet the paddle turns because
the forces act at different points. Compare angular and linear impulse.
The free film and pinned curtain report travel along the launch axis.
These tests use 10 mm grid spacing, a 1 kPa tensile limit and a 10 m/s
numerical sound speed. They keep the material points clear of tank walls.
In the brake trial, the 64 g striker slowed from 1 to 0.645 m/s as
64 g of liquid accelerated to a mean speed of 0.355 m/s.

| Experiment | Control | Example input | Goal |
| --- | --- | --- | --- |
| [waterbrake](../robophysics/tasks_data/waterbrake.json) | drive force | 6.4 N | Drive a 64 g striker for 10 ms. Transfer 23 mN s to the same mass of water in zero gravity. |
| [jetspin](../robophysics/tasks_data/jetspin.json) | launch speed | 1.0 m/s | Set the initial speed of two offset water jets to rotate the paddle 25° in zero gravity. |
| [liftfilm](../robophysics/tasks_data/liftfilm.json) | launch speed | 0.7 m/s | Launch the water upward in zero gravity to raise the center of the sheet 23 mm. |
| [shield](../robophysics/tasks_data/shield.json) | launch speed | 1.05 m/s | Set the initial stream speed to deflect the center of the hanging curtain by 37 mm. |

### Floating bodies and driven tools

The tank runs at 2.5 kHz with gravity, 16 mm grid cells, a 1 kPa
tensile limit and a [2 ms transfer residual](fluids.md#controlling-transfer-damping).
It reports every 10 ms. Total water is the reference volume computed from
mass. Volume change is the average change in particle volume relative to
that reference. The rail constrains the two tools to horizontal motion.
Only the spherical ends interact with water. The driver resists the net
horizontal water impulse. In the relay trial the receiver has a separate
passive joint and the travel stops keep the spheres apart.

Halving the step changed the ball's minimum center height from 45.15 to
46.15 mm, peak float tilt from 11.20° to 10.97°, the opposing impulse
from 132.43 to 132.67 mN s and receiver travel from 11.10 to 10.84 mm.
These goals refer to the packaged discretizations. Grid resolution matters
too. For example, in the 1.2 N slider trial after 190 ms, changing
from 16 mm cells and 400 µs steps to 8 mm cells and 200 µs steps changed
driver travel from 123 to 166 mm. Use this for controlled comparisons.
Physical drag and impact loads would require calibration.

| Experiment | Control | Example input | Goal |
| --- | --- | --- | --- |
| [entry](../robophysics/tasks_data/entry.json) | launch force | 1.8 N | Push the ball down for 20 ms. Reach a lowest center height of 46 mm. |
| [raft](../robophysics/tasks_data/raft.json) | edge force | 0.55 N | Load the marked edge for 40 ms to reach a peak pitch of 11°. |
| [oar](../robophysics/tasks_data/oar.json) | drive force | 1.2 N | Pull the carriage across the water to accumulate 132 mN s of opposing horizontal impulse. |
| [relay](../robophysics/tasks_data/relay.json) | launch force | 1.6 N | Drive the left slider for 50 ms. Move the right slider 11 mm through water alone. |

### Water and elastic solids

Open [Liquid with Stress](http://localhost:8767/#group=Liquid&signal=Stress)
in Studio. Each drop, jet or paddle pushes on a deformable tetrahedral
mesh. The mesh pushes back on the water. **Stress** colors each face
by its adjacent element's von Mises stress. **Net water force** takes
the magnitude of the total water impulse on the solid during each 4 ms
interval and divides by 4 ms. Opposing jets can give a small net force
even while twisting the fin.

| Experiment | Input | What to compare |
| --- | --- | --- |
| [touchjet](../robophysics/tasks_data/touchjet.json) | 0.85 m/s | Follow a 64 mL slug through the rubber's response to 12.86 mm of travel by a 55 g probe. |
| [twistflow](../robophysics/tasks_data/twistflow.json) | 0.85 m/s per jet | Two opposite 30 mL jets twist the fin 20.84°. Compare net impulse with angular impulse at the clamp. |
| [deflector](../robophysics/tasks_data/deflector.json) | 0.8 m/s downward | Redirect a drop with a rubber pad inclined at 32°. The water center shifts 29.14 mm horizontally. |
| [hammer](../robophysics/tasks_data/hammer.json) | 0.8 m/s | Compare the 11.57 N peak backing load with the force on the front of the stop and watch 128 mL reverse direction. |
| [softscale](../robophysics/tasks_data/softscale.json) | 7 extra doses | Start with 8 mL and add 56 mL. Compare a [motion-based estimate](sensors.md#weighing-falling-water) with the last 40 ms of support force. |
| [splashpad](../robophysics/tasks_data/splashpad.json) | 0.82 m/s peak | A 32 ms pulse lifts the plate by 13.12 mm. The water center rises 19.50 mm. |
| [wetbeam](../robophysics/tasks_data/wetbeam.json) | 1.05 N per tip | Apply equal forces for 20 ms. At 76 ms the dry tip has risen 49.12 mm and the tip carrying 27 mL has risen 36.56 mm. |
| [wetpaddle](../robophysics/tasks_data/wetpaddle.json) | 0.36 m/s | The drive ramps up for 24 ms. After 72 ms the carriage has moved 21.60 mm and the tip trails by 19.79 mm. |

The first four trials set the initial water velocity once. The scale
accepts a whole number of extra 8 mL doses at launch. The beam drive
ends after five control intervals and the splash plate stops after eight.
Gravity acts in the drop, scale, launcher and submerged paddle. The other
experiments isolate the imposed motion without gravity. The probe in
`touchjet` contacts the rubber, with no separate water load on its shaft.

Halving the internal timestep kept all eight examples within their goal
tolerances. The tip difference changed from 12.57 to 13.02 mm. The grid
uses 10 mm cells, or 15 mm for the submerged paddle. Peak loads depend on
the discretization and the reduced sound speed of 10 m/s. The channel
impact illustrates impulse transfer. Predicting a pipe pressure surge
would require different acoustic parameters and independent validation.
See the [contact and refinement tests](fluids.md#water-and-elastic-solids).

### Vibration and isolation

The [vibration model](oscillator.md) resolves the motion in 2 ms steps.
The 50 Hz readings report displacement from equilibrium. Peak readings
include all intervening steps. Work equals stored energy plus dissipation
in these initially stationary tests. For the moving shaker, work uses
the base velocity and spring and damper forces at the attachment point.

The red carriage on the rear track and the teal carriage at the front
of the absorber bench receive identical sinusoidal drives. The gold
auxiliary mass connects to the front carriage by the blue spring.
Compare the last 25 samples using root mean square (RMS) displacement.
At 4 Hz, bare and fitted RMS travel were 22.45 and 0.90 mm. At 3 Hz
they were 10.39 and 24.24 mm. Negative reduction means the absorber
increased vibration. The instantaneous displacements remain available.

The rocking platform uses small angles. The wave model linearizes a
taut line with fixed ends about its straight configuration. It uses
17 discrete masses and reports the third from the right. The end of the
drive pulse launches a traveling disturbance that reflects at the supports.
The shaft couples two rotors with relative twist and viscous damping.
Supports and springs are ideal linear elements without collisions or
travel stops. The coil turns and housings are illustrative.

| Experiment | Control | Example input | Goal |
| --- | --- | --- | --- |
| [resonance](../robophysics/tasks_data/resonance.json) | drive frequency | 4 Hz | Set the frequency of a 0.52 N sinusoidal drive to reach 33 mm of motion. |
| [absorber](../robophysics/tasks_data/absorber.json) | drive frequency | 4 Hz | Reduce carriage vibration by 96% over the final half-second. Compare with 3 Hz. |
| [beats](../robophysics/tasks_data/beats.json) | left pulse | 2 N | Pulse the red carriage for 30 ms. Transfer enough motion for the other carriage to reach 19 mm. |
| [isolation](../robophysics/tasks_data/isolation.json) | base frequency | 7 Hz | Shake the base through ±12 mm. Keep the payload’s peak excursion near 8 mm. |
| [shock](../robophysics/tasks_data/shock.json) | pulse force | 2.5 N | Pulse the lower mount for 30 ms. Reach a peak sensor acceleration of 11.5 m/s². |
| [rocking](../robophysics/tasks_data/rocking.json) | edge force | 0.75 N | Load the red end of the platform until peak tilt reaches 7.4°. |
| [wave](../robophysics/tasks_data/wave.json) | pulse amplitude | 0.05 N | Drive the red mass with a 100 ms half-sine. Reach 5.6 mm of peak motion at the gold mass. |
| [torsion](../robophysics/tasks_data/torsion.json) | drive torque | 0.032 N m | Apply torque for 100 ms to twist the shaft by a maximum of 29°. |

### Electric drives

The [inductive drive model](oscillator.md#motor-with-winding-inductance)
uses 1 ms midpoint steps and samples every 10 ms. Stored energy includes
kinetic, elastic, inductive and capacitive terms where present. The winch
adds gravitational energy relative to the starting height. Work from
current integrates the signed motor output. Negative values indicate net
generation. Load energy and winding heat are portions of dissipation.
A short-circuited winding can brake the rotor after supply voltage drops
to zero. The capacitor remains connected, so energy can flow back.

The differential drive assumes pure rolling on a plane with the center
of mass on the axle. The plate shows a 100 mm grid. The axle center is
the measured point. Wheel spacing is 130 mm and wheel radius is 35 mm.
The 12 mm center circle sets the tolerance. Swap the voltages to mirror
the turn. The reaction wheel has no external torque about its axis.

The arm drives a load through a torsion spring. A 100 Hz controller
uses position error, motor speed and compensation for the load spring,
with voltage clipped to ±6 V. Its score uses the larger of final
deviation from 48° and the greatest overshoot above 48°. Keeping the
48° command and removing speed feedback increased the peak from
49.02° to 83.18°. The actuator models assume constant coefficients.
The cases, markings and coil turns show the mechanism schematically.

| Experiment | Control | Example input | Goal |
| --- | --- | --- | --- |
| [motor](../robophysics/tasks_data/motor.json) | supply | 5 V | Reach 31 rad/s from rest. Compare peak current and final current. |
| [generator](../robophysics/tasks_data/generator.json) | shaft torque | 0.13 N m | Turn the shaft to dissipate 178 mJ in the 3 Ω load. |
| [regen](../robophysics/tasks_data/regen.json) | launch torque | 0.4 N m | Apply torque for 60 ms and store a peak of 54 mJ in the capacitor bank. |
| [voicecoil](../robophysics/tasks_data/voicecoil.json) | coil voltage | 2.6 V | Pulse the winding for 140 ms. Reach a peak plunger excursion of 35 mm. |
| [servo](../robophysics/tasks_data/servo.json) | command angle, speed feedback | 48 °, 0.45 V s/rad | Reach 48° within 2° and limit overshoot to 2°. Try zero speed feedback. |
| [differential](../robophysics/tasks_data/differential.json) | left voltage, right voltage | 2.1 V, 3.4 V | Steer with separate wheel voltages. Bring the axle center within 12 mm of the target. |
| [winch](../robophysics/tasks_data/winch.json) | supply | 3.6 V | Lift the 180 g load by 84 mm against gravity. |
| [reaction](../robophysics/tasks_data/reaction.json) | pulse voltage | 2.2 V | Power the wheel for 100 ms to rotate the free body 18° clockwise. |

### Pneumatics

These experiments run [compressible air circuits](pneumatics.md) at 100 Hz
control, with internal steps of 0.5 ms or less. The cutaways show piston
motion and the space occupied by gas. Dimensions of ports, dead space,
rods and housings are schematic. Dials and pressure readings use **absolute**
pressure. Room air is 101.325 kPa. Read the numeric signals for pressure
outside the dial range. Flow is the mean over the last 10 ms, positive
in the indicated direction. Work by load and heat into gas are signed
cumulative transfers. Piston position increases downward for the clamp
and vacuum lift, to the right for the sled and upward elsewhere.

| Experiment | Control | What to try |
| --- | --- | --- |
| [airlift](../robophysics/tasks_data/airlift.json) | 65% inlet | Raise 2.5 kg against gravity and a return spring. Halving the opening cuts travel from 75.13 to 38.07 mm. |
| [airclamp](../robophysics/tasks_data/airclamp.json) | 72% inlet | Compare pressure and pad reaction. Switch to −100% after 20 steps to vent the cylinder. |
| [vacuum](../robophysics/tasks_data/vacuum.json) | 72% suction | Lift a fixed 1.5 kg mass against an air leak. Halving the opening reduces rise from 34.42 to 2.26 mm. |
| [meterout](../robophysics/tasks_data/meterout.json) | 55% exhaust | Keep the inlet open. Shut the exhaust to trap more air and slow the sled. |
| [tandem](../robophysics/tasks_data/tandem.json) | 14 N driver force | Push the red piston down. The follower rises by 31.41 mm while the total air mass stays constant. |
| [airspring](../robophysics/tasks_data/airspring.json) | 14 N per piston | Compare sealed cylinders. The cooled piston on the right settles 6.24 mm lower at nearly the same pressure. |
| [compressor](../robophysics/tasks_data/compressor.json) | 52 N peak force | Pump at 5 Hz. Two one-way valves deliver 50.88 mg to the tank in three cycles. |
| [cushion](../robophysics/tasks_data/cushion.json) | 45% bleed | Drop a 0.85 kg mass at 1.35 m/s. Check peak recoil and end stop loss together. |

The clamp has a 40 mm [viscoelastic](#viscoelasticity) cube bonded to
both plates. The plate follows the cylinder, which feels the pad reaction
from the preceding internal step. The solver counts the moving surface
mass once in the piston. At 72% opening the plate compresses the pad by
6.04 mm. Halving the internal step reduces the peak work discrepancy
between gas drive and pad. The vacuum lift assumes a fixed connection to
its load. It omits cup attachment and release.

In the cushion, closing the valve stores enough energy to hit the upper
stop on rebound. Opening it fully gives little rebound but loses 381 mJ
at the lower stop. The 45% setting avoids both impacts over the 190 ms
observation window. The load is still moving at the end of that window.

### Heat transfer and actuation

Open the [eight temperature maps](http://localhost:8767/#group=Thermal&signal=Temperature+map)
in Studio. **Temperature** colors the simulated material in kelvin. The
legend spans both trials when comparing inputs. **Shape** restores the
part colors. Other frames, supports and motor housings retain their
display colors. The policy camera records shape and part colors. For
thermal sensing, read the state channels.

| Experiment | Example input | What to compare |
| --- | --- | --- |
| [heatprobe](../robophysics/tasks_data/heatprobe.json) | 12 K initial contrast | The two warm readings agree within 0.002 K. The cooler tips differ by 4.28 K after 500 ms. |
| [insulation](../robophysics/tasks_data/insulation.json) | 6 W per sample for 2 s | At 3.5 s, the coating is hotter than the bare surface but its core is 3.99 K cooler. |
| [scanheat](../robophysics/tasks_data/scanheat.json) | 32 mm/s | Sweep a 45 W heater past the gold marks. At half speed, the same 112.5 J creates a hotter spot but barely affects the sensor at 70 mm. |
| [fin](../robophysics/tasks_data/fin.json) | 180 W/(m² K) extra cooling | The front tip cools to 318.06 K in 5 s. The passive tip is still at 348.03 K. |
| [cutout](../robophysics/tasks_data/cutout.json) | 1.2 V | The center of the resistive trace reaches 360 K and trips the cutoff at 1.54 s. At 1 V it opens at 2.205 s. |
| [heatbend](../robophysics/tasks_data/heatbend.json) | 8 W per strip for 3 s | The bonded strip bends down and then up as heat diffuses. After 5 s it has risen 1.60 mm while the uniform strip is still 0.70 mm below its start. |
| [heatgrip](../robophysics/tasks_data/heatgrip.json) | 6 W per finger | Watch the gap close to the 6 mm pin. Force reaches 0.656 N per finger after 5 s. At half power the fingers never reach it. |
| [brakeheat](../robophysics/tasks_data/brakeheat.json) | 40 N | The flywheel stops after 13 turns. The brake absorbs 24.2 J and the lining temperature rises by 0.94 K at its peak. |

The [layered heat model](conduction.md) uses one spatial dimension in
each part. Readouts come from the cell temperatures or interpolation at
the sensing depth. Sample A in the [touch study](thermal-touch.md) is
on the left and sample B is on the right. The rear tips start at 310 K
and the first input lowers the front tips' starting temperature. Ignore
the two effusivity fractions while `observed` is zero. The untriggered
cutoff similarly stores zero in `trip_s` until `opened` becomes one.

The scan heater deposits power in proportion to the rail length it
overlaps. The fin bases stay at 350 K in 293.15 K air. Both fins have a
baseline heat transfer coefficient of 8 W/(m² K). The cooling control
adds to this coefficient on the front fin. The trace has 0.3 Ω resistance
at 293.15 K and a temperature coefficient of 0.0039 per K. Current and
Joule heating update every 5 ms with both terminals held at 293.15 K.

The two strip experiments share a temperature field between identical
thermal specimens and report energy **per specimen**. The bending test
heats the top face. The grip test heats each finger throughout its volume.
The free tip motion and the cantilever stiffness determine the reaction
at a rigid stop. The model omits heat transfer through the pin, friction,
thermal feedback from strain and large rotations.

The brake assumes constant friction and uniform annular pressure.
Friction work enters the interface between the rotor and lining. The
solver splits the heat according to the two adjacent half-cell
conductances and follows diffusion through both rings. These examples
use illustrative properties and omit wear, temperature-dependent friction
and lateral temperature variations.

The [tests](../tests/test_viewer_heat.py) repeat all eight trials at
half the internal timestep. They check the goals, energy balances,
probe contrast, cutoff, tip forces and heat-map geometry.

## Add a Studio example

To try a task privately, run `python -m robophysics.viewer path/to/task.json`.
To include a task in the shared library, put a complete task JSON file in
[`robophysics/tasks_data`](../robophysics/tasks_data) with an ASCII identifier
as the filename stem, such as `bench_test.json`. Run `make run` from the
checkout to reload the library. The stem becomes the name for
`robophysics.make("bench_test")` and the URL `/scene/bench_test`.

Studio discovers packaged tasks at startup. Each needs renderable geometry
and a valid reset because the library builds previews from the first frame.
A new task appears under **Other** with its collision geometry and zero
input clipped to its bounds. For a scripted example, add its input to
`_DEMOS` in [viewer.py](../robophysics/viewer.py). The comparison halves
the first input while keeping its timing. Use `_ALTERNATIVES` to set one
channel to a constant instead. Choose a change that crosses the goal
boundary from the same reset. For an illustrated model,
add a featured entry and matching housing in
[graphics.js](../robophysics/viewer_data/graphics.js). The model follows
recorded poses. Only shapes in the physical scene affect contacts.
From a checkout, run `python -m scripts.studio_replays` to regenerate
`docs/replays.zip` with one offline HTML file per packaged example using
seed 42. Run `make test` to check the viewer, experiments and recorded pairs.

### Compare trials

In **Signals**, the button below the chart changes one input channel.
Live Studio simulates it on demand. The offline file includes both runs.
The original trace and current trace share the same time and value axes.
Δ is current minus original at the selected frame. Differences between
percentages use percentage points (pp). An imported sequence of a different
length shares a reference only over the common part of the recordings.

**CSV** writes one row per frame with run, seed, step, time in seconds,
success, reward, control values and sensor values. Frame zero is the reset
and has no action or reward. A row's action drove the interval ending at
that sample. After a comparison, join the original and trial rows on step.
**Export actions** saves just the current input schedule as JSON. Use
**Import actions** for sequences with multiple changes. The live editor
reproduces constant inputs and a single change exactly.

## Load a task and render a camera

Write the built-in task to `push.json`, then load it as you would a custom
scene. Each row of the action array controls an independent world, called
a lane. Lane 0 gets zero force and lane 63 gets 2 N.

```python
import json
from pathlib import Path

import numpy as np
from robophysics.task_config import TaskConfig
from robophysics.tasks import example

path = Path("push.json")
path.write_text(json.dumps(example("push"), indent=2), encoding="utf-8")
task = TaskConfig.from_dict(json.loads(path.read_text(encoding="utf-8")))
batch, description = task.build(size=64, seed=42)
camera = batch.camera("side", *task.camera_size)

action = np.linspace(0, 2, batch.size)[:, None]
for _ in range(12):
    state, reward, success = batch.step(action)
frame = camera.render(lane=63)
print(description["state_names"], state[-1], reward[-1], success[-1])
print(frame.rgb.shape, frame.depth.shape, frame.instance.shape)
```

The image shapes are `(96, 128, 3)`, `(96, 128)` and `(96, 128)`.
Render before the next step to align the images with the sensor sample.
Rendering runs on CPU. The serializable `description` includes the task,
action units and bounds, sensor names, camera shapes, software versions
and model hashes. Save it with the actions and seed for replay.

## Step and reset

Supply one row per lane and one column per entry in `batch.action_names`.
State and reward have the batch size as their first dimension. Success
has one Boolean per lane when the scene has a goal and is `None` otherwise.
The caller decides when to stop, including whether to use `task.max_steps`.
`batch.reset()` restarts all lanes and seeded sensor streams.
`batch.observe()` reads the current sample at time
`batch.suite.sample / batch.control_hz` in seconds.

To use CUDA, [install the CUDA extra](README.md#choose-an-installation)
and select the device before building the batch. Construction captures a
CUDA graph. You can pass NumPy arrays or CUDA tensors. Results stay on the GPU.

```python
from robophysics.task_config import TaskConfig
from robophysics.tasks import example

config = example("push")
config["kwargs"]["device"] = "cuda"
batch, description = TaskConfig.from_dict(config).build(size=64, seed=42)
state, reward, success = batch.step([[2.0]] * batch.size)
print(state.device)
```

If you already have a scene dictionary, use the lower-level constructor
directly. This skips the outer task settings and recording metadata.

```python
from robophysics.tasks import TaskBatch, example

config = example("push")
batch = TaskBatch(config["kwargs"]["scene"], 64, control_hz=config["control_hz"], seed=42)
```

## Change the scene

To try a heavier payload, change the mass in kilograms before building a
new batch. This saves a separate task and leaves the original file intact.

```python
import json
from pathlib import Path

from robophysics.task_config import TaskConfig

config = json.loads(Path("push.json").read_text(encoding="utf-8"))
objects = config["kwargs"]["scene"]["model"]["objects"]
ball = next(obj for obj in objects if obj["name"] == "payload")
ball["params"]["mass"] = 0.16
batch, description = TaskConfig.from_dict(config).build(size=2, seed=7)
Path("heavy.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
```

## Scene format

Start with the [contact example](../robophysics/tasks_data/push.json) or
[powered station](../robophysics/tasks_data/station.json). These JSON files
contain all physical inputs. The format accepts data only. It loads no Python
plugins or remote assets.

- `format` is `robophysics.scene/1`. The default `physics_hz` is 500 and must
  be an integer multiple of `control_hz`. Each action lasts one control interval.
- `model.type` selects `station` or `assembly`. Station accepts the
  [powered tap](world.md#robot-contact-and-feedback) parameters `charge`,
  `supply`, `aperture` and `probes`. Its command is arm torque in ±0.6 N m.
- An assembly can include one `robot` with inline `urdf` XML and
  optional `q` and `v`. Use revolute, prismatic or continuous joints
  and fixed links. Position targets require bounded active joints. Enable `exact_boxes` on the robot
  for oriented boxes or `approximate` for enclosing sphere chains. Specify
  `link_pairs` by probe indices for selected self-contact. The solver enforces
  URDF speed and position limits and linear mimic constraints. Zero-rated
  joints are passive and omitted from the action vector.
- Joint controls follow URDF traversal order. The default expects effort.
  Optional `robot.drive` contains joint-order `kp` and `kd` vectors and
  changes actions to absolute position targets with URDF bounds. The
  optional `robot.motor` accepts [motor parameters](world.md#motor-response).
  For `robot.cups`, specify a list of [suction cup](world.md#suction-and-contact-layers)
  arguments. One vacuum input in Pa follows the joint inputs for each cup.
  See [vacuum pickup](../robophysics/tasks_data/vacuum_pick.json) and
  [coupled jaws](../robophysics/tasks_data/jaw_center.json).
- Use `static_meshes` for fixed, two-sided collision surfaces. Each entry
  takes a unique name, vertices in world metres, indexed triangular faces
  and optional friction. Add a movable `mesh_body` object with the same
  geometry fields under `params`, plus mass and a world COM position.
  Movable meshes need closed convex components. The batch solver reserves
  candidates for each fixed triangle. Use compact collision meshes.
- Use `network` for a bonded deformable material as in
  [breakable strip](../robophysics/tasks_data/snap_strip.json).
  See [material contact](world.md#bonded-materials) for constraints.
- Optional model fields include `floor`, `floor_friction`, `continuous`, `iterations`
  and `surfaces`. The floor is absent unless specified. Each surface
  maps a contact site to friction and optional stiffness, damping, kinetic
  friction (`kinetic`) and transition speed (`transition`).
- A `robot.base_speed` pair enables a free root with linear and angular
  speed caps. `base_rotation` sets the initial rotation matrix. Include the
  six passive coordinates at the start of all joint vectors. Positions
  3 through 5 start at zero. The action vector excludes passive joints.
  `robot.closures` accepts link names or body indices in `first` and
  `second`, local points `a` and `b`, and optional `stabilization`.
  Add `length` for a rigid rod. Set `robot.slip_speed` for dry joint
  friction and `robot.pad_compliance` for stiffness, damping and patch radius.
- Use `robot.series_motor` for direct voltage commands as in
  [coil lift](../robophysics/tasks_data/coil_lift.json). It takes the
  SeriesMotor coefficients and replaces drive and motor settings.
  `robot.round_sides` controls cylinder and capsule tessellation.
  `robot.meshes` maps URDF filenames to inline `vertices` and `faces`
  arrays with optional friction. No file lookup occurs.
- Assembly `objects` is an ordered list of unique names, types and optional
  constructor `params`. Supported [object factories](objects.md) include
  door, drawer, button, parallel_gripper, motor, screw_press, heater, scale,
  ball, box and roller_conveyor. Named `materials` set contact friction for balls, boxes,
  grippers and rollers. Drawer friction is joint resistance in newtons.
  [Connected assemblies](objects.md#connected-assemblies) provide additional
  named mechanisms and prewired circuits. WorldBatch
  [contact and circuit limitations](world.md#batch-functional-worlds-on-cpu-or-cuda)
  apply. The format does not describe arbitrary circuit wiring.
- Optional `actions` append scalar controls after the robot commands. For a
  drawer named tray use
  `{"field":"tray.panel.effort","low":-5,"high":5,"unit":"N"}`.
  Provide at least one control. Boolean inputs are unsupported.
- The ordered `sensors` list defines the policy state. Each entry needs a
  unique `name` and `source`. Optional `kind` selects field, touch, wrench,
  pressure or load. The [sensor calibration](sensors.md) fields gain, bias,
  limits, noise, resolution and delay are optional. Vector channels flatten
  in row-major order with zero-based suffixes. Camera names select calibrated
  pinhole views from `scene.cameras`. Image dimensions are height then width.
- An optional `goal` selects a sensor field, target and positive tolerance.
  Reward is negative absolute error. Success means the current sample falls
  within tolerance. A passing sample can be followed by a failure. Without
  a goal the reward is zero and success is unknown.

The scene digest hashes canonical JSON. Record it with the world model ID,
control rate, seed, batch size, device and package versions. Exact replay
assumes the same execution settings. Compare across devices with tolerances.

## Record and replay with other applications

Both applications accept the same `push.json` created above. Each installs
its own pinned revision of RoboPhysics. Use Python 3.12 and Git in a fresh
environment for the application you choose. Run the commands in the directory
containing `push.json` and choose a fresh output path for each recording.

### RoboGoGoGo

[Record a single episode](https://github.com/RoboGoGoGo/RoboGoGoGo/blob/main/docs/robophysics.md)
and replay the resulting ZIP file.

```sh
python -m pip install "git+https://github.com/RoboGoGoGo/RoboGoGoGo.git"
robogogogo run --config push.json --seed 0 --output runs/push
robogogogo physics replay runs/push/task-000-seed-0.zip
```

### RoboScenario

[Collect a batch](https://github.com/RoboGoGoGo/RoboScenario/blob/main/docs/physics.md)
of 32 worlds with images from lane 1. Replay the recording directory.

```sh
python -m pip install "git+https://github.com/RoboGoGoGo/RoboScenario.git"
python -m roboscenario physics collect runs/batch --config push.json --worlds 32 --camera-lane 1
python -m roboscenario physics replay runs/batch
```

The RoboGoGoGo command uses a random policy. Look for `"verified": true`
in the replay output from either application. A reproduced episode
can still miss the task goal.

[Documentation index](README.md) · [RoboPhysics quickstart](../README.md#install-and-run)


## Catalog robots

Each trial uses a 25 Hz action and a 1 kHz internal feedback controller.
The packaged models include the RoboAssets link geometry, inertias, limits
and target poses. Studio shows a matched second trial under **Signals**.

~~~python
import robophysics

env = robophysics.make("team_push")
state, info = env.reset(seed=42)
for _ in range(env.config.max_steps):
    state, reward, terminated, truncated, info = env.step([1.0, 1.0])
print(dict(zip(env.spec["state_names"], state)), info["success"])
~~~

* **team_push** takes left and right gait rates in [0, 1]. The controller
  evaluates each leg trajectory at elapsed time multiplied by its rate.
  Use [1, 0] for the single-gait comparison. The goal requires at least
  300 mm of forward travel and at most 10 degrees of absolute yaw.
  The force readings average the forward component over 40 physics steps.
  The two accumulated impulses are in mN s. Use the
  [benchmark](robotics-readiness.md) to retain individual joint torques.
* **panda_reach** takes one fraction in [0, 1] of the joint displacement
  from lift to carry. The paired runs use 1 and 0.5.
* **scara_transfer** takes the same type of command from pick to transfer.
  The quill retracts first. Compare 1 with 0 to hold the initial pose.

Each arm follows a smooth one-second reference and settles for 0.6 seconds.
The goal uses the largest absolute joint error as a percentage of that
joint's range, with a 2% tolerance relative to the full destination.
These unloaded simulations use joint limits and effort saturation. They
omit external contacts, grasping and payload dynamics.
