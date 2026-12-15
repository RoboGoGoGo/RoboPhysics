# RoboPhysics

Experimental Python physics kernels for robot simulation. Inputs and outputs use
SI units. NumPy is the only required dependency. The optional CPU backend
compiles the same Python functions with Numba. No C++ build is required.

## Install and check

```sh
python -m pip install -e '.[fast,validation]'
python -m unittest discover -s tests -v
NUMBA_DISABLE_JIT=1 python -m unittest discover -s tests -v
```

## Articulated dynamics

The solver handles fixed-base trees of rigid links, welded bodies and revolute
joints. It projects link inertia, gravity and velocity-dependent forces into
joint space, solves for acceleration and integrates with semi-implicit Euler.
It takes joint torques directly. Contacts, joint limits, actuator dynamics,
and constraints between branches are excluded.

```python
import mujoco
from robophysics.arm import Arm, rollout

arm = Arm.from_mujoco(mujoco.MjModel.from_xml_path("arm.xml"))
# q and v have shape (batch, joints), tau has shape (batch, steps, joints).
states = rollout(arm, q, v, tau, dt=0.001, refresh=1)
positions = states[:, :, 0]
velocities = states[:, :, 1]
```

MuJoCo is optional for model import and independent validation. The importer
expects one or zero hinges per body, zero reference angles and joints at
body origins. Use the arm model without a sliding gripper. The rollout runs
independently of MuJoCo and returns every post-step state.

### Accuracy and throughput

Run from the checkout with an arm MJCF, such as robosuite's Panda robot XML.
The model and its assets must be available locally.

```sh
OPENBLAS_NUM_THREADS=1 NUMBA_NUM_THREADS=8 python -m benchmarks.arm path/to/robot.xml
```

The benchmark samples 64 initial states and torque sequences with seed 42.
It compares poses, accelerations and 200 steps of motion against MuJoCo with
constraints and actuation disabled and explicit damping. It fails on a mismatch
in full mode. Timings are median warm throughput over five batches including
trajectory output. They exclude model import and compilation.

At `refresh=1` the solver rebuilds dynamics every step. Larger values reuse
the factored mass matrix and gravity and velocity bias across the specified
number of steps. Torques and damping still change every step. Check trajectory
error on the intended workload before using this approximation. Agreement in
free space does not establish contact accuracy or real-world performance.
