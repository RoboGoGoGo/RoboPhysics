"""Many-body contact checks for collapsing stacks and a sliding granular gate."""

import numpy as np

from robophysics import World
from robophysics.arm import Arm
from robophysics.contact import Sphere
from robophysics.grain_trials import GrainTrial
from robophysics.rigid import Body, step_bodies


def collapse(check):
    """Pull alternate bases from a bank of eight-block towers."""
    towers = 8 if check.quick else 32
    dt, steps = 0.002, 110
    blocks = [
        Body(0.1, [0, 0.08 * i, 0.02 + 0.04 * j], half_extents=[0.02] * 3, friction=0)
        for i in range(towers)
        for j in range(8)
    ]
    for body in blocks[::16]:
        body.velocity[0] = 2
    expected = np.array([0.2 * (towers // 2), 0, 0])
    weight = 9.81 * 0.1 * len(blocks)
    errors = []
    hits = ()
    for _ in range(steps):
        hits = step_bodies(blocks, dt, floor=0, iterations=64, previous_contacts=hits)
        expected[2] -= dt * weight
        expected[2] += sum(h.impulse[2] for h in hits if h.other is None)
        errors.append(0.1 * np.sum([b.velocity for b in blocks], axis=0) - expected)
    positions = np.array([b.position for b in blocks]).reshape(towers, 8, 3)
    check.details.update(blocks=len(blocks), towers=towers, steps=steps, dt_s=dt)
    check.error("momentum_Ns", errors, 1e-9)
    # Tilting blocks can push the base horizontally. With a frictionless
    # floor it is the horizontal motion of each entire tower that is known.
    check.error("center_travel_m", positions[::2, :, 0].mean(1) - 2 * steps * dt / 8, 1e-10)
    check.error("remaining_stack_m", positions[::2, 1:, 2] - (0.02 + np.arange(7) * 0.04), 0.002)
    check.error("untouched_stack_m", positions[1::2, :, 2] - (0.02 + np.arange(8) * 0.04), 0.001)


def hopper(check):
    """Compare a closed hopper to the same system as the gate slides open."""
    for speed, label in [(0.0, "closed"), (0.28, "open")]:
        trial = GrainTrial("hopper", 50)
        g = trial.grains
        peak = 0.0
        for _ in range(25):
            trial.advance(speed)
            peak = max(peak, g.overlap)
        mass_fraction = trial.measure()["dispensed_g"] / (1000 * g.mass.sum())
        check.details.update(grains=len(g.x), duration_s=0.5)
        check.details[label + "_dispensed_fraction"] = mass_fraction
        check.error(label + "_overlap_fraction", peak, 0.15)
        check.error(label + "_bed_penetration_m", np.maximum(0, g.radius - g.x[:, 2]), 0.001)
        if speed:
            check.error("retained_fraction", 1 - mass_fraction, 0.1)
        else:
            check.error("leaked_fraction", mass_fraction, 0)


def islands(check):
    """One slow stack shares a floor with independent resting blocks."""
    groups = 8 if check.quick else 32
    blocks = [
        Body(0.2, [0, i * 0.25, 0.025 + j * 0.05], half_extents=[0.04, 0.04, 0.025])
        for i in range(groups)
        for j in range(4 if i == 0 else 1)
    ]
    model = {"dt": 0.002, "bodies": blocks, "floor": 0}
    world = World(**model, iterations=4)
    world.step_adaptive(max_contact_error=1e-4, max_iterations=512, max_substeps=1)
    report = world.diagnostics()
    uniform = World(**model, iterations=report.solver_iterations)
    uniform.step()
    full = uniform.diagnostics().contact_row_updates
    support = sum(h.impulse[2] for h in world.contacts if h.other is None)
    check.details.update(
        islands=report.contact_islands,
        blocks=len(blocks),
        passes=report.solver_iterations,
        row_updates=report.contact_row_updates,
        uniform_row_updates=full,
    )
    check.error("island_count_error", report.contact_islands - groups, 0)
    check.error("update_ratio", report.contact_row_updates / full, 0.5)
    check.error("residual_m_s", report.contact_error, 1e-4)
    check.error("overlap_m", report.max_penetration, 1e-5)
    check.error("support_impulse_Ns", support - len(blocks) * 0.2 * 9.81 * world.dt, 1e-4)


def cuda_history(check):
    """Compare warm and cold passes across independently varied sphere stacks."""
    import torch

    from robophysics.world_batch import WorldBatch

    lanes, ticks = (32, 8) if check.quick else (1024, 64)
    scale = np.random.default_rng(127).uniform(0.8, 1.2, (lanes, 4))
    balls = [Body(0.2, [0, 0, 0.025 + 0.05 * i], radius=0.025) for i in range(4)]
    check.details.update(worlds=lanes, ticks=ticks, device=torch.cuda.get_device_name())
    for prefix in ("cold", "warm"):
        w = World(dt=0.002, bodies=balls, iterations=4, floor=0, warm_start=prefix == "warm")
        b = WorldBatch(w, lanes, device="cuda", fused=True, body_density=scale)
        passes = 0
        residuals, positions, supports = [], [], []
        for _ in range(ticks):
            state, report = b.step_adaptive(max_contact_error=1e-4, max_iterations=256)
            passes += report.solver_iterations
            residuals.append(report.contact_error)
            positions.append(torch.stack([state[f"body.{i}.position"][:, 2] for i in range(4)], 1))
            supports.append(sum(r.impulse[:, 2] for r in b.contacts if r.other == "floor"))
        check.details[prefix + "_mean_passes"] = passes / ticks
        centers = torch.stack(positions).cpu().numpy()
        gaps = np.concatenate((centers[:, :, :1] - 0.025, np.diff(centers, axis=2) - 0.05), axis=2)
        impulse = torch.stack(supports).sum(0).cpu().numpy()
        check.error(prefix + "_residual_m_s", torch.stack(residuals).cpu().numpy(), 1e-4)
        check.error(prefix + "_overlap_m", np.minimum(gaps, 0), 1e-5)
        check.error(
            prefix + "_support_Ns", impulse - scale.sum(1) * 0.2 * 9.81 * w.dt * ticks, 1e-4
        )
    check.error(
        "iteration_ratio",
        check.details["warm_mean_passes"] / check.details["cold_mean_passes"],
        0.5,
    )


def grippers(count):
    arm = Arm(
        np.zeros(2 * count + 1, dtype=int),
        np.arange(-1, 2 * count),
        np.zeros((2 * count + 1, 3)),
        np.array([np.eye(3)] * (2 * count + 1)),
        np.tile([1.0, 0.0, 0.0], (2 * count, 1)),
        np.zeros((2 * count + 1, 3)),
        np.zeros((2 * count + 1, 3, 3)),
        np.r_[0.0, np.full(2 * count, 0.08)],
        np.zeros(2 * count),
        np.zeros(2 * count),
        np.zeros(3),
        np.ones(2 * count, dtype=bool),
    )
    pads = [Sphere(i + 1, (0.0, i // 2, 0.0), 0.005) for i in range(2 * count)]
    bodies = [Body(0.2 if i else 0.02, [0, i, 0], radius=0.02) for i in range(count)]
    return {
        "dt": 0.001,
        "arm": arm,
        "spheres": pads,
        "bodies": bodies,
        "q": np.tile([-0.025, 0.025], count),
        "iterations": 2,
        "limits": np.tile([-0.05, 0.05], (2 * count, 1)),
        "frictionloss": np.full(2 * count, 0.1),
    }


def gripper_islands(check):
    """One light payload changes convergence for just one of the grippers."""
    count = 8 if check.quick else 32
    scene = grippers(count)
    actions = {"arm.effort": np.tile([3.0, -3.0], count)}
    options = {"max_contact_error": 1e-5, "max_iterations": 512, "max_substeps": 1}
    team = World(**scene)
    state, _ = team.step_adaptive(actions, **options)
    report = team.diagnostics()
    # Both payload masses have independent two-joint reference solutions.
    refs = []
    for obj in scene["bodies"][:2]:
        model = grippers(1)
        model["bodies"] = [Body(obj.mass, [0, 0, 0], radius=0.02)]
        w = World(**model)
        ref, _ = w.step_adaptive({"arm.effort": [3.0, -3.0]}, **options)
        refs.append(ref)
    errors = []
    for i in range(count):
        ref = refs[min(i, 1)]
        errors.extend(state["arm.v"][2 * i : 2 * i + 2] - ref["arm.v"])
        errors.extend(state[f"body.{i}.velocity"] - ref["body.0.velocity"])
    full = 2 * count * report.solver_iterations
    check.details.update(
        grippers=count,
        joints=2 * count,
        islands=report.contact_islands,
        passes=report.solver_iterations,
        row_updates=report.contact_row_updates,
        uniform_row_updates=full,
    )
    check.error("island_count_error", report.contact_islands - count, 0)
    check.error("independent_velocity_m_s", errors, 1e-12)
    check.error("residual_m_s", report.contact_error, 1e-5)
    check.error("overlap_m", report.max_penetration, 1e-6)
    check.error("update_ratio", report.contact_row_updates / full, 0.5)


def cuda_grippers(check):
    """Compare a full CUDA batch to independent scalar robot scenes."""
    import torch

    from robophysics.world_batch import WorldBatch

    count, lanes = (8, 4) if check.quick else (32, 32)
    scene = grippers(count)
    w = World(**scene)
    batch = WorldBatch(w, lanes, device="cuda", contact_capacity=2 * count)
    force = np.random.default_rng(169).uniform(2.5, 3.5, (lanes, count, 1))
    effort = (force * [1.0, -1.0]).reshape(lanes, -1)
    options = {"max_contact_error": 1e-5, "max_iterations": 512}
    state, report = batch.step_adaptive({"arm.effort": effort}, **options)
    actual = torch.cat([state["arm.v"], *[state[f"body.{i}.velocity"] for i in range(count)]], 1)
    reference = []
    work = []
    for cmd in effort:
        w.reset()
        ref, _ = w.step_adaptive({"arm.effort": cmd}, max_substeps=1, **options)
        reference.append(
            np.concatenate([ref["arm.v"], *[ref[f"body.{i}.velocity"] for i in range(count)]])
        )
        work.append(w.diagnostics().contact_row_updates)
    updates = report.contact_row_updates.cpu().numpy()
    full = 2 * count * report.solver_iterations
    check.details.update(
        device=torch.cuda.get_device_name(),
        worlds=lanes,
        grippers=count,
        joints=2 * count,
        velocity_coordinates=8 * count,
        possible_pairs=2 * count**2 + count * (count - 1) // 2,
        contact_capacity=2 * count,
        passes=report.solver_iterations,
        mean_row_updates=float(updates.mean()),
        uniform_row_updates=full,
    )
    check.error("contact_count_error", report.contact_count.cpu().numpy() - 2 * count, 0)
    check.error("island_count_error", report.contact_islands.cpu().numpy() - count, 0)
    check.error("velocity_m_s", actual.cpu().numpy() - reference, 1e-12)
    check.error("residual_m_s", report.contact_error.cpu().numpy(), 1e-5)
    check.error("work_difference", updates - work, 0)
    check.error("update_ratio", updates / full, 0.5)


def cuda_gripper_rollout(check):
    """Replay time-varying grip commands and compare one lane to the CPU."""
    from time import perf_counter

    import torch

    from robophysics.world_batch import WorldBatch

    count, lanes, ticks = (8, 4, 8) if check.quick else (32, 32, 64)
    scene = grippers(count)
    scene["iterations"] = 32
    w = World(**scene, warm_start=True)
    batch = WorldBatch(w, lanes, device="cuda", contact_capacity=2 * count)
    force = np.random.default_rng(318).uniform(2.5, 3.5, (ticks, lanes, count, 1))
    effort = (force * [1.0, -1.0]).reshape(ticks, lanes, -1)
    inputs = {"arm.effort": torch.as_tensor(effort, device=batch.device)}
    batch.capture()
    batch.step({"arm.effort": inputs["arm.effort"][0]})
    durations = []
    repeated = []
    for trial in range(3):
        batch.reset()
        torch.cuda.synchronize()
        start = perf_counter()
        trace = batch.rollout(inputs, fields=["arm.q", "arm.v"])
        torch.cuda.synchronize()
        durations.append(1000 * (perf_counter() - start) / ticks)
        if trial == 0:
            initial = trace
        else:
            repeated.extend(float((trace[k] - initial[k]).abs().max()) for k in trace)
    check.details.update(
        worlds=lanes,
        grippers=count,
        ticks=ticks,
        passes=scene["iterations"],
        device=torch.cuda.get_device_name(),
        median_batch_step_ms=float(np.median(durations)),
    )
    check.error("replay_difference", repeated, 0)
    # A rollout includes its initial state. Compare only post-step samples.
    reference = [w.step({"arm.effort": cmd[0]}) for cmd in effort]
    for key, metric in [("arm.q", "position_m"), ("arm.v", "velocity_m_s")]:
        actual = initial[key][1:, 0].cpu().numpy()
        check.error(metric, actual - np.stack([r[key] for r in reference]), 1e-10)
