"""Many-body contact checks for collapsing stacks and a sliding granular gate."""

import numpy as np

from robophysics import World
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
