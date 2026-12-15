"""Compare unconstrained forward dynamics and trajectories using an external MJCF."""

import argparse
import json
from time import perf_counter

import mujoco as mj
import numpy as np
from mujoco import rollout as mj_rollout

from robophysics.arm import Arm, dynamics, rollout


def reference(model, q, v, tau, dt):
    model.opt.disableflags |= (
        mj.mjtDisableBit.mjDSBL_CONSTRAINT
        | mj.mjtDisableBit.mjDSBL_CONTACT
        | mj.mjtDisableBit.mjDSBL_ACTUATION
        | mj.mjtDisableBit.mjDSBL_EULERDAMP
    )
    model.opt.integrator = mj.mjtIntegrator.mjINT_EULER
    model.opt.timestep = dt
    arm = Arm.from_mujoco(model, ignore_frictionloss=True)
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
                errors.append(
                    [
                        np.max(abs(d.qacc - np.linalg.solve(M, torque - bias))),
                        np.max(abs(pos - d.xpos)),
                        np.max(abs(rot - d.xmat.reshape(-1, 3, 3))),
                    ]
                )
            out[b, t, 0] = d.qpos
            out[b, t, 1] = d.qvel
    return out, np.max(errors, axis=0)


def throughput(run, count):
    elapsed = []
    for _ in range(5):
        start = perf_counter()
        run()
        elapsed.append(perf_counter() - start)
    return int(count / np.median(elapsed))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("xml")
    parser.add_argument("--batch", type=int, default=64)
    parser.add_argument("--steps", type=int, default=200)
    parser.add_argument("--dt", type=float, default=0.001)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--threads", type=int, default=8)
    args = parser.parse_args()
    import numba

    numba.set_num_threads(args.threads)
    if numba.config.DISABLE_JIT:
        raise RuntimeError("Enable JIT to compare parallel throughput")
    model = mj.MjModel.from_xml_path(args.xml)
    arm = Arm.from_mujoco(model, ignore_frictionloss=True)
    rng = np.random.default_rng(args.seed)
    shape = (args.batch, model.nv)
    lo, hi = np.where(model.jnt_limited[:, None], model.jnt_range, [-1.0, 1.0]).T
    q = (lo + hi) / 2 + rng.uniform(-0.35, 0.35, shape) * (hi - lo)
    v = rng.uniform(-1, 1, shape)
    times = args.dt * np.arange(args.steps)[None, :, None]
    tau = 2 * np.sin(
        times * rng.uniform(1, 30, shape)[:, None] + rng.uniform(-3, 3, shape)[:, None]
    )
    ref, errors = reference(model, q, v, tau, args.dt)
    print(
        json.dumps(
            {
                "seed": args.seed,
                "batch": args.batch,
                "steps": args.steps,
                "dt": args.dt,
                "dof": model.nv,
                "max_acceleration_error": errors[0],
                "max_position_error_m": errors[1],
                "max_rotation_matrix_error": errors[2],
            }
        )
    )
    if not np.all(errors < 1e-8):
        raise RuntimeError("Forward dynamics mismatch")
    data = [mj.MjData(model) for _ in range(args.threads)]
    initial = np.column_stack((np.zeros(args.batch), q, v, np.zeros((args.batch, model.na))))
    count = args.batch * args.steps
    with mj_rollout.Rollout(nthread=args.threads) as pool:

        def baseline():
            return pool.rollout(
                model, data, initial, tau, control_spec=mj.mjtState.mjSTATE_QFRC_APPLIED
            )[0]

        np.testing.assert_allclose(
            baseline()[:, :, 1 : 1 + 2 * model.nv],
            ref.reshape(args.batch, args.steps, -1),
            atol=1e-9,
        )
        print(
            json.dumps(
                {
                    "engine": "mujoco",
                    "version": mj.__version__,
                    "threads": args.threads,
                    "steps_s": throughput(baseline, count),
                }
            )
        )
    for refresh in (1, 2, 4, 8):

        def run(refresh=refresh):
            return rollout(arm, q, v, tau, args.dt, refresh)

        states = run()
        if refresh == 1:
            np.testing.assert_allclose(states, ref, rtol=1e-8, atol=1e-9)
        diff = states[:, :, 0] - ref[:, :, 0]
        metrics = {}
        for kind, unit in ((mj.mjtJoint.mjJNT_HINGE, "rad"), (mj.mjtJoint.mjJNT_SLIDE, "m")):
            errors = diff[:, :, model.jnt_type == kind]
            if errors.size:
                metrics["rms_" + unit] = np.sqrt(np.mean(errors**2))
                metrics["max_" + unit] = np.max(abs(errors))
        print(
            json.dumps(
                dict(
                    engine="robophysics",
                    threads=numba.get_num_threads(),
                    refresh=refresh,
                    steps_s=throughput(run, count),
                    **metrics,
                )
            )
        )


if __name__ == "__main__":
    main()
