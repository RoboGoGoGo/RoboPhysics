import numpy as np
import pytest
from test_contact import sheet
from test_elastic_contact import block
from test_fixture import slide
from test_gears import rotor
from test_impact_events import channel
from test_rigid import jaws

from robophysics import World
from robophysics.contact import Sphere
from robophysics.fixture import Gear
from robophysics.functional import Machine, Spring
from robophysics.mechanisms import JointCoupling, PointClosure
from robophysics.rigid import Body
from robophysics.scene import Fixed, StaticScene

ZERO = (0, 0, 0)


def test_energy_budget_refines_stiff_spring_and_rolls_back():
    joint = slide(q=0.06)
    world = World(
        Machine(Spring(joint, 500, rest=0.04), fixtures=[joint]),
        dt=0.01,
        gravity=ZERO,
        iterations=3,
    )
    assert world.diagnostics().mechanical_energy == pytest.approx(0.1)
    state, n = world.step_adaptive(max_energy_error=0.003)
    # Implicit spring update reduces energy by (1 + k dt^2 / m) per substep.
    expected = 0.1 / (1 + 0.1 / n**2) ** n
    report = world.diagnostics(max_energy_error=0.003)
    assert n == report.substeps == 4 and report.solver_iterations == 12
    assert report.mechanical_energy == pytest.approx(expected)
    assert report.energy_drift == pytest.approx(expected - 0.1)
    assert report.stable
    assert world.diagnostics(max_energy_error=1e-6).violations == ("energy_drift",)
    snapshot = world.state_dict()
    with pytest.raises(FloatingPointError, match="energy_drift"):
        world.step_adaptive({"fixture.0.effort": 2.0}, max_energy_error=1e-10, max_substeps=2)
    assert world.state_dict() == snapshot and report == world.diagnostics(max_energy_error=0.003)
    assert state["fixture.0.q"] < 0.06
    world.restore(snapshot)
    assert world.diagnostics().energy_drift == 0
    assert world.diagnostics().substeps == 0


def test_gear_transmission_and_robot_energy():
    a, b = rotor(0, v=1), rotor(1, v=-2)
    w = World(Machine(fixtures=[a, b], gears=[Gear(0, 1, -2)]), dt=0.001, gravity=ZERO)
    w.step(steps=100)
    report = w.diagnostics(max_energy_error=1e-12)
    assert report.mechanical_energy == pytest.approx(0.5 * (a.inertia + 4 * b.inertia))
    assert report.stable and report.constraint_error < 1e-14
    arm = World(arm=jaws(), constraints=[JointCoupling(0, 1, -2)], dt=0.001)
    arm.apply_impulse(1, ZERO, [0.2, 0, 0])
    arm.step(steps=5)
    assert arm.diagnostics().mechanical_energy == pytest.approx(0.05)
    assert abs(arm.diagnostics().energy_drift) < 1e-14


def test_closure_refinement_and_overlaps():
    world = World(arm=jaws(), q=[0, 0.001], constraints=[PointClosure(1, 2, ZERO, ZERO)], dt=0.01)
    assert world.diagnostics().constraint_error == pytest.approx(0.001)
    _, n = world.step_adaptive(max_constraint_error=0.0005)
    assert n == 4
    assert world.diagnostics().constraint_error == pytest.approx(0.001 * 0.8**4)
    block = Body(1, [0, 0, 0.049], half_extents=[0.05] * 3)
    sphere = Body(1, [0.097, 0, 0.049], radius=0.05)
    scene = StaticScene([Fixed([0.19, 0, 0.049], radius=0.05)])
    world = World(dt=0.001, gravity=ZERO, bodies=[block, sphere], floor=0, scene=scene)
    report = world.diagnostics()
    assert not report.stable and report.violations == ("max_penetration",)
    assert report.max_penetration == pytest.approx(0.007)
    before = world.state_dict()
    with pytest.raises(FloatingPointError, match="max_penetration"):
        world.step_adaptive(max_penetration=1e-8, max_substeps=1)
    assert world.state_dict() == before
    probe = Sphere(1, (0, 0, 0.007), 0.01)
    world = World(dt=0.001, arm=jaws(), spheres=[probe], floor=0)
    assert world.diagnostics().max_penetration == pytest.approx(0.003)


def test_event_energy_and_geometric_diagnostics():
    w = channel(1)
    w.step_adaptive(max_energy_error=1e-10)
    report = w.diagnostics()
    assert report.stable and report.contact_count == 2 and report.solver_iterations == 0
    assert report.energy_drift == pytest.approx(0, abs=1e-10)
    assert report.mechanical_energy == pytest.approx(200)


def test_soft_energy_and_missing_measurements():
    pad = block()
    pad.v[:, 2] = 0.5
    world = World(dt=1e-4, gravity=ZERO, materials={"pad": pad})
    world.step()
    assert world.diagnostics().mechanical_energy == pytest.approx(pad.energy())
    assert abs(world.diagnostics().energy_drift) < 1e-12
    world = World(dt=1e-4, gravity=ZERO, materials={"cloth": sheet()})
    assert world.diagnostics().stable is None
    assert world.diagnostics(max_energy_error=1e-3).stable is None
    before = world.state_dict()
    with pytest.raises(ValueError, match="unavailable"):
        world.step_adaptive(max_energy_error=1e-3)
    assert world.state_dict() == before
    for bad in [-1, True, np.nan, np.inf, "invalid"]:
        with pytest.raises(ValueError):
            world.diagnostics(max_energy_error=bad)


def test_stack_continues_from_prior_passes_and_rejects_unresolved_contact():
    bodies = [
        Body(0.2, [0, 0, 0.025 + i * 0.05], half_extents=[0.04, 0.04, 0.025]) for i in range(4)
    ]
    world = World(dt=0.002, bodies=bodies, floor=0, iterations=4)
    world.step()
    coarse = world.diagnostics(max_contact_error=0.0001)
    assert coarse.violations == ("contact_error",)
    assert coarse.contact_error > 0.001
    world.reset()
    state, n = world.step_adaptive(max_contact_error=0.0001, max_iterations=256, max_substeps=1)
    fine = world.diagnostics(max_contact_error=0.0001)
    assert n == 1 and fine.stable
    assert 4 < fine.solver_iterations <= 256
    assert fine.max_penetration < coarse.max_penetration / 10
    reference = World(dt=0.002, bodies=bodies, floor=0, iterations=fine.solver_iterations)
    for key, expected in reference.step().items():
        np.testing.assert_allclose(state[key], expected, atol=1e-12)
    saved = world.state_dict()
    with pytest.raises(FloatingPointError, match="contact_error"):
        world.step_adaptive(max_contact_error=1e-12, max_iterations=8, max_substeps=1)
    assert saved == world.state_dict() and fine == world.diagnostics(max_contact_error=0.0001)
    with pytest.raises(ValueError):
        world.step_adaptive(max_iterations=128)


def test_separating_contact_does_not_require_an_impulse():
    ball = Body(1, [0, 0, 0.1], radius=0.1)
    ball.velocity[2] = 1
    world = World(dt=0.002, bodies=[ball], floor=0, iterations=1)
    world.step_adaptive(max_contact_error=0, max_iterations=8)
    assert world.diagnostics().solver_iterations == 1
    assert world.diagnostics().contact_error == 0
