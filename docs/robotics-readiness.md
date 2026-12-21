# Robotics readiness

RoboPhysics supports controlled simulation studies and synthetic robot observations. The evidence here covers specific models and workloads. General locomotion, moving-base handoff and transfer to hardware remain open.

## What the current runs establish

* In [cooperative lift](world.md#shared-robots), both pads raised the same free crate from 36 to 126.1 mm. Leaving the right pad open kept it at 36 mm. With the wider [CUDA parameter sweep](cuda.md#vary-physics-within-a-batch), 1,266 of 2,048 matched models reached the target with both pads and zero did with one. The narrower task profile succeeded on all eight seeds.
* The [13-task sweep](physics-sweep.json) compares two controls from each of 104 physical starts. In 83 pairs the final outcomes differed. In the [dynamics-only sweep](dynamics-sweep.json), the start stayed fixed within each task and all eight default pose histories per task were distinct. This measures sensitivity to synthetic parameters. Distinct trajectories alone say little about whether the range represents real hardware.
* The [eight-dog recording](https://github.com/RoboGoGoGo/RoboGraphics/blob/419fca1112e1bdbdde0fa4bb2b56c8560373b924/examples/record_pack.py) runs the native 12-axis RoboAssets tree with six passive base coordinates. One sphere under each foot contacts a plane. Joint torques track a scripted gait with 30–50 mm amplitudes. Over two seconds the simulated dogs advanced 0.153–0.298 m. [Watch the clip](https://raw.githubusercontent.com/RoboGoGoGo/RoboGraphics/419fca1112e1bdbdde0fa4bb2b56c8560373b924/docs/quadrupeds.mp4). Display offsets separate independent worlds. The eight display lanes have no interaction. [Shared populations](#shared-populations) instead solve cross-robot contact and a common load. The experiment supplies no evidence of learned balance, fall recovery or stable long-duration walking.
* In an earlier 2 ms run with higher feedback gains and six solver iterations, lane 3 exceeded the rear-left knee speed limit by 0.000041077 rad/s. The successful run used 1 ms, eight iterations and lower gains. Changing several variables together leaves their individual contributions unresolved. With the CPU active-set correction, the original 2 ms, six-iteration high-gain run completed 1,001 ticks in all eight lanes. This addresses the reported limit violation. It does not establish contact convergence. A failed batch rolls back atomically. The exception reports peak joint limit residuals over the call, using zero-based indices including the passive base, in coordinate or coordinate-speed units. Other failure types may report lane indices alone.
* [Mixed material contact](deformable-materials.md#shared-material-steps) transfers load from a probe through stitched fabric to a deformable block. The shared grid also supports wet contact. [Held-out hardware replay](calibration.md) tests a separate unloaded hinge. RMS angle error reaches 0.929 rad at 500 ms on the energy-shaping log. There is no comparable measured validation here for the dog, grippers or textile.
* [Existing validation](../README.md#accuracy-and-limits) includes contact, conservation and step refinement. The 1 ms rolling-sphere spin comparison exceeds the archived tolerance. That issue is independent of the dog experiment.

## Reference audit

The comparison uses the public guides, examples and interfaces. No external engine was installed or benchmarked. RaiSim distributes the runtime as [binary packages](https://github.com/raisimTech/raisim2Lib#raisim2). Its numerical internals were outside this review.

| Area | Reference capability | Current boundary | Useful next experiment |
| --- | --- | --- | --- |
| Batched models | Alloy [samples mass and friction per world](https://github.com/argonrobotics-ai/alloy/blob/main/docs/public/how-to/randomise-parallel-worlds.md) and reports [world health](https://github.com/argonrobotics-ai/alloy/blob/main/docs/public/guides/health.md). | [Per-lane density and friction](cuda.md#vary-physics-within-a-batch) share geometry. A single bad lane rejects the call with a full index list. | Measure accepted transitions per second including rendering and explore different topologies. |
| Terrain and locomotion | [RaiSim examples](https://github.com/raisimTech/raisim2Lib/blob/main/examples/CMakeLists.txt) exercise height fields, tracked vehicles, leg control and tactile sensing. | [Terrain trials](#terrain-trials) cover rough ground, slopes, small steps, body guards and feedback. | Check loose obstacles, sustained climbing and fall recovery under larger disturbances. |
| Shared interaction | [RaiSim](https://raisim.com/) shows multiple quadrupeds in one world. | [Team](world.md#shared-robots) combines URDF branches and contacts. [Up to 32 mobile dogs](#shared-populations) pushed a common load in one world. Each lane is still independent. | Check moving-base handoff and recovery near vertical pitch. |
| Contact fidelity | [RaiSim material pairs](https://raisim.com/sections/MaterialSystem.html) include rolling and spinning resistance. | [Sphere resistance](calibration.md#sphere-coast) supports floors and fixed terrain. Pad twisting uses the patch model. [Hardware checks](calibration.md#motor-and-robot-recordings) add inverse dynamics and foot-load processing to the measured hinge study. | Fit slide, roll, spin, rebound and suction loss from measurements. Check held-out speeds, shapes, payloads and timestep convergence. |
| Mixed materials | [Alloy](https://github.com/argonrobotics-ai/alloy#alloy-physics-engine) coordinates rigid bodies, cloth, soft solids, granular material and liquids. Its guide also documents limits on mixing. | [Shared material steps](deformable-materials.md#shared-material-steps) couple sheets, elastic bodies, spherical robot probes and a liquid grid on CPU. [Colliding fragments](deformable-materials.md#colliding-fragments-and-loose-grains) and loose grains couple to robot probes on CPU and CUDA in a separate solver. | Measure long-run drift, arbitrary surface collisions and CUDA parity across mixed models. |

## Ownership across the stack

RoboAssets should keep geometry, collision proxies, physical measurements, uncertainty and sensor mounts together. RoboPhysics owns dynamics, contact laws, solver diagnostics and independent state. RoboScenario should assemble those models into shared tasks and own control timing and scoring. RoboGraphics consumes the simulated poses and keeps visual variation independently selectable. RoboPolicy evaluation should group related physical starts together, hold out robots and environments and exclude privileged state and outcome labels from inputs. A deployment claim requires separate hardware evidence.

## Terrain trials

Use an environment with RoboAssets and RoboPhysics, or supply a local
robot_dog URDF with --urdf. The example expects the asset's link and collision names.

```sh
python benchmarks/locomotion.py stairs --seconds 5 --output stairs.npz
python benchmarks/locomotion.py rough --seed 1057 --push -3 --seconds 5 --output feedback.npz
python benchmarks/locomotion.py rough --seed 1057 --push -3 --seconds 5 --no-feedback --output baseline.npz
```

The 1 kHz run uses an unactuated base, torque limits, four feet, twelve leg
guards and three belly spheres. At 750 ms World.apply_impulse applies a
world-frame lateral impulse in N s at a link-local point through the robot
mass matrix. The feedback controller adjusts stride, height and lateral
foot placement from simulated base state. The comparison retains joint PD.
Each file has T+1 states (18 coordinates, 18 rates and row-major base rotation),
T rows of commanded actuator effort, lateral impulses and normal loads by foot.
A push occurs after observing the state and before computing that tick's torque.

[Recorded results](locomotion.json) include a 5.5% grade, 12 mm risers with
180 mm treads, and random heights within ±8 mm at 80 mm spacing. Five seconds
on the steps produced contact with three treads and 0.416 m of progress.
On three fresh rough grids the feedback runs advanced 0.622, 0.617 and
0.807 m against 0.482, 0.439 and 0.803 m with joint PD alone. All stayed
within 60 degrees of upright. Lateral error reached 0.218 m on seed 3451.
Slip is mean tangential contact speed over foot contacts above 1 N.
None of these short runs exercised a body strike or demonstrated recovery.

To reuse the geometry, pass a list of meshes from robophysics.terrain.heightfield
or rough_ground, or the tuple from stairs, to StaticScene. In an assembly task,
terrain entries have name, type and params fields using the same function names
and keyword arguments. Static mesh indices come first, then terrain in input
order, with one fixed site per tread. Height arrays are indexed by y then x.
Dense meshes cost more in WorldBatch because contact candidates are fixed.

## Two dogs pushing one crate

The [shared push](../benchmarks/team_push.py) puts two mobile inspection
dogs in one World. Each has its own 12 commanded joints, six passive
coordinates and three bumper spheres ahead of the cameras. All cross-robot
contact pairs are enabled. The only command is joint effort. The 3 kg
crate has a sliding coefficient of 0.07 before mixing with the floor.
Both controllers use the same gait and correct heading in their own
mount frames. Neither observes the other robot or the crate.

The packaged team_push task and the benchmark share the same RoboAssets model, feedback law and contact order. Run from the RoboPhysics root, or append
`--urdf path/to/robot_dog.urdf` to use an exported asset.

```sh
for mode in both left right neither; do
  python -m benchmarks.team_push --walk "$mode" --output "push-$mode.npz"
done
```

[Four deterministic runs](team-push.json) use the same initial state.
The two active dogs moved the crate 0.359 m with 0.98° absolute final yaw.
Forward forces exceeded 1 N on both sides together for 271 ms. The two
forward impulses were 5.39 and 5.26 N s. With one gait disabled the other
dog still moved the crate over 0.34 m, but yaw increased to 28.6° or 27.9°.
With both disabled the crate moved under 0.03 mm. This demonstrates the
effect of load placement on yaw. It does not establish learned cooperation.

Each file stores T+1 states with both 18-coordinate vectors, both velocity
vectors, crate position and row-major rotation. Add the fixed mount positions
to the base translations. The base_frames field gives the two world rotations.
For interval k, effort[k] contains two rows of twelve torques. crate_forces_N[k]
contains the two world-space contact forces on the crate averaged over 1 ms.

## Shared populations

Run `python -m benchmarks.team_push --count 32 --seconds 1.5 --output group.npz`.
Each dog adds 18 coordinates, 22 collision probes and 1.5 kg of shared payload.
The crate grows along the line of dogs. Use --walk left or right to actuate
only that half. The scalar solver sweeps cross-robot bounding intervals and
inverts independent mass blocks before solving coupled contacts in canonical
order. WorldBatch still enumerates the fixed candidate list for graph capture.

[16 and 32 dog runs](population.json) reached simultaneous load above 1 N
per dog for 189 and 139 ms respectively. The 32-dog case moved one 48 kg
beam 129 mm in 1.5 simulated seconds. This took about 41 s locally with
Numba and one BLAS thread. These are synchronized controllers on flat ground.
Mass and contact arrays still grow with the coordinate count.

## Flight, recovery and batched gaits

Run with the same dog asset as the terrain trials. Both scripts accept --urdf.

```sh
python -m benchmarks.agility --push 1 --output hops.npz
python -m benchmarks.agility --rough --push -1 --output uneven.npz
python -m benchmarks.agility --stride .023 --jumps 4 --output bounds.npz
python -m benchmarks.gait_batch --device cuda --worlds 1024 --output gaits.npz
```

The jump controller transitions from thrust to flight on support loss and
upward velocity. Descending contact triggers landing. Recovery requires at
least 550 ms since landing, 50 consecutive ticks of bounded tilt and speed,
three loaded feet at the check, all landings and no guard strike. An optional
lateral impulse occurs 85 ms into each flight. The feet use linear 42 kN/m,
90 N s/m contact layers. [Recorded results](agility.json) include short
rebounds and peak summed loads over 1.5 kN. Those impact loads have no
hardware calibration. Recovery means returning to stance after a perturbation.
A prone robot still needs a different controller.

The independent gait worlds sample 1.5 to 3 Hz diagonal gaits, stride,
link density and friction. All 19 collision probes are enabled. Extra stop
iterations enforce joint speed bounds. States are [T+1, worlds, 45] in the
same order as the terrain trials. Efforts and vertical loads use T intervals.
The 1,024-world run produced 1,024,000 intervals on one RTX A6000. Time covers
the feedback loop and transfer to the host, excluding setup and compression.
No fall in the first second establishes only short-horizon stability.

## Repeated grasp and release

```sh
python -m benchmarks.lift_cycles --worlds 1024 --device cuda --cycles 10 --patch-radius 0
python -m benchmarks.lift_cycles --worlds 1024 --device cuda --cycles 10 --patch-radius .005
```

The [matched runs](lift-cycles.json) use identical density and friction samples,
a 500 Hz simulation, 25 Hz controls and two retries per placement. Odd lanes
intentionally start with insufficient closure. Both pads must exert over 1 N
inward. The expert uses crate height to correct slip and requires five hold
intervals within 7 mm of 127 mm, followed by set-down and release. After
a miss, it opens, waits for the payload to settle and increases closure.
Height is privileged state. No policy was trained in this experiment.

| Contact radius | Worlds completing all ten | Total placements | Valid intervals |
| --- | ---: | ---: | ---: |
| Point | 76 / 1,024 | 3,550 | 181,976 |
| 5 mm | 1,024 / 1,024 | 10,240 | 333,862 |

Point contacts allow rotation about the line between the pads. A crate can
tip and land on its side. With a finite patch the solver shares a friction
budget between sliding and torsional resistance. Normal compliance stays at
7,500 N/m and 15 N s/m. All 512 deliberately weak grasps recovered with the
5 mm parameter. That radius is a modeling choice without hardware calibration.
These results demonstrate sensitivity to contact assumptions for one box and
fixture geometry. Timings exclude rendering and vary with GPU load.

For custom recording, call `robophysics.collection.lift_worlds` followed by
`LiftCycles(world, cycles=..., retries=...)`. Read the initial obs, call step
and pair the returned action and interval force with the new obs. Exclude
intervals where valid is false. Terminal failures are labeled and remain
separate from simulator errors, which still raise and roll back a batch.
