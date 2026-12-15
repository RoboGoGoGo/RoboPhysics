"""Compare unconstrained forward dynamics and trajectories using an external MJCF."""
import argparse
import json
from time import perf_counter

import mujoco as mj
import numpy as np

from robophysics.arm import Arm, dynamics, rollout


def reference(model, q, v, tau, dt):
    model.opt.disableflags |= (mj.mjtDisableBit.mjDSBL_CONSTRAINT
                               | mj.mjtDisableBit.mjDSBL_ACTUATION
                               | mj.mjtDisableBit.mjDSBL_EULERDAMP)
    model.opt.integrator = mj.mjtIntegrator.mjINT_EULER
    model.opt.timestep = dt
    arm = Arm.from_mujoco(model)
    d = mj.MjData(model)
    out = np.empty((*tau.shape[:2], 2, model.nv))
    errors = []
    for b in range(len(q)):
        mj.mj_resetData(model, d)
        d.qpos[:] = q[b]
        d.qvel[:] = v[b]
        M, bias, pos, rot = dynamics(arm, q[b], v[b])
        for t, torque in enumerate(tau[b]):
            d.qfrc_applied[:] = torque
            mj.mj_step(model, d)
            if t == 0:
                errors.append([np.max(abs(d.qacc - np.linalg.solve(M, torque - bias))),
                               np.max(abs(pos - d.xpos)),
                               np.max(abs(rot - d.xmat.reshape(-1, 3, 3)))])
            out[b, t, 0] = d.qpos
            out[b, t, 1] = d.qvel
    return out, np.max(errors, axis=0)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("xml")
    parser.add_argument("--batch", type=int, default=64)
    parser.add_argument("--steps", type=int, default=200)
    parser.add_argument("--dt", type=float, default=0.001)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    model = mj.MjModel.from_xml_path(args.xml)
    arm = Arm.from_mujoco(model)
    rng = np.random.default_rng(args.seed)
    shape = (args.batch, model.nv)
    lo, hi = np.where(model.jnt_limited[:, None], model.jnt_range, [-1., 1.]).T
    q = (lo + hi) / 2 + rng.uniform(-0.35, 0.35, shape) * (hi - lo)
    v = rng.uniform(-1, 1, shape)
    times = args.dt * np.arange(args.steps)[None, :, None]
    tau = 2 * np.sin(times * rng.uniform(1, 30, shape)[:, None] + rng.uniform(-3, 3, shape)[:, None])
    ref, errors = reference(model, q, v, tau, args.dt)
    print(json.dumps(dict(seed=args.seed, batch=args.batch, steps=args.steps, dt=args.dt,
                          dof=model.nv, max_acceleration_error=errors[0],
                          max_position_error_m=errors[1], max_rotation_matrix_error=errors[2])))
    if not np.all(errors < 1e-8):
        raise RuntimeError("Forward dynamics mismatch")
    for refresh in (1, 2, 4, 8):
        def run():
            return rollout(arm, q, v, tau, args.dt, refresh)
        states = run()
        if refresh == 1:
            np.testing.assert_allclose(states, ref, rtol=1e-8, atol=1e-9)
        elapsed = []
        for _ in range(5):
            start = perf_counter()
            run()
            elapsed.append(perf_counter() - start)
        diff = states[:, :, 0] - ref[:, :, 0]
        print(json.dumps(dict(refresh=refresh, steps_s=int(args.batch * args.steps / np.median(elapsed)),
                              rms_rad=np.sqrt(np.mean(diff**2)), max_rad=np.max(abs(diff)))))


if __name__ == "__main__":
    main()
