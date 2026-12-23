"""Cross-check partitioned robot contacts against an unsplit fixed-pass solve."""

import numpy as np
import pytest

from benchmarks.validation.dense import grippers
from robophysics import World
from robophysics.mechanisms import JointCoupling
from robophysics.rigid import Body, PadCompliance


def _compare_fixed(model, effort, groups):
    ref, split = World(**model), World(**model)
    action = {"arm.effort": effort}
    expected = ref.step(action)
    result, _ = split.step_adaptive(
        action, max_contact_error=1.0, max_iterations=model["iterations"], max_substeps=1
    )
    assert split.diagnostics().contact_islands == groups
    for key in expected:
        np.testing.assert_allclose(result[key], expected[key], atol=1e-13, rtol=1e-13)
    for a, b in zip(ref.contacts, split.contacts, strict=True):
        np.testing.assert_allclose(a.impulse, b.impulse, atol=1e-13)
        assert a.spin_impulse == pytest.approx(b.spin_impulse, abs=1e-13)
    return split


@pytest.mark.parametrize("count", [2, 4])
def test_shared_payload_and_joint_transmission(count):
    model = grippers(count)
    effort = np.tile([3.0, -3.0], count)
    # Each pair of opposing sliders shares a free object. A transmission
    # between two left jaws must connect both grippers in the solve.
    _compare_fixed(model, effort, count)
    model["constraints"] = [JointCoupling(0, 2)]
    _compare_fixed(model, effort, count - 1)


def test_idle_joint_stops_free_flight_and_spinning_pads():
    scene = grippers(4)
    scene["pad_compliance"] = PadCompliance(40000.0, 20.0, 0.003)
    scene["bodies"][1].angular_momentum[0] = 1e-4
    scene["bodies"][-1].position[1] += 3
    scene["bodies"][-1].velocity[1] = 0.2
    scene["limits"][-1, 0] = 0.025
    split = _compare_fixed(scene, np.tile([3.0, -3.0], 4), 3)
    state = split.observe()
    assert state["arm.v"][-1] == pytest.approx(0)
    assert state["arm.v"][-2] > 0
    assert state["body.3.velocity"][1] == pytest.approx(0.2)
    assert any(abs(h.spin_impulse) > 0 for h in split.contacts)


def test_parallel_stacks_and_grippers_keep_distinct_impulses():
    scene = grippers(8)
    scene["floor"] = -0.2
    scene["bodies"].append(Body(1, [0, 20, -0.1], radius=0.1))
    world = World(**scene, warm_start=True)
    options = {"max_contact_error": 1e-5, "max_iterations": 512, "max_substeps": 1}
    world.step_adaptive({"arm.effort": np.tile([3.0, -3.0], 8)}, **options)
    report = world.diagnostics()
    assert report.contact_islands == 9
    assert report.contact_row_updates < report.solver_iterations * report.contact_count / 2
    saved = world.state_dict()
    with pytest.raises(FloatingPointError, match="contact_error"):
        world.step_adaptive(
            {"arm.effort": np.tile([5.0, -5.0], 8)},
            max_contact_error=1e-14,
            max_iterations=2,
            max_substeps=1,
        )
    assert saved == world.state_dict()
    world.step_adaptive(**options)
    assert world.diagnostics().warm_starts > 0
