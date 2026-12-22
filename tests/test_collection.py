import numpy as np
import pytest

from robophysics.collection import LiftCycles, lift_worlds
from robophysics.task_config import host


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_cycles(device):
    if device == "cuda" and not pytest.importorskip("torch").cuda.is_available():
        pytest.skip("requires CUDA")
    w, _ = lift_worlds(2, device=device, friction=(0.95, 1.0))
    roll = LiftCycles(w, cycles=1, weak_first=[False, True])
    rows = []
    for _ in range(48):
        item = roll.step()
        rows.append(item)
        mat = w.poses(links=True)
        q = host(roll.obs["arm.q"])
        np.testing.assert_allclose(host(mat["probe.0"])[:, 0, 3], -0.084 + q[:, 1], atol=1e-9)
        np.testing.assert_allclose(host(mat["probe.1"])[:, 2, 3], 0.036 + q[:, 2], atol=1e-9)
        np.testing.assert_allclose(host(mat["body.0"])[:, :3, 3], host(roll.obs["body.0.position"]))
        if (roll.phase >= 6).all():
            break
    np.testing.assert_array_equal(host(roll.phase), [6, 6])
    np.testing.assert_array_equal(host(roll.errors), [0, 1])
    for k in ("placed", "terminal"):
        np.testing.assert_array_equal(np.stack([host(r[k]) for r in rows]).sum(0), [1, 1])
    assert np.any(~np.stack([host(r["valid"]) for r in rows])[:, 0])


def test_no_retries():
    w, _ = lift_worlds(1)
    c = LiftCycles(w, cycles=1, retries=0, weak_first=[True])
    for _ in range(8):
        row = c.step()
    assert row["failed"][0] and row["terminal"][0] and c.completed[0] == 0


def test_interval():
    w, _ = lift_worlds(1)
    cmd = {"arm.target_q": [0.006, 0.045, 0.006, 0.045]}
    w.step(cmd, steps=67)
    save = w.state_dict()
    sites = ("probe.0", "probe.1", "floor", "body.0")
    _, f = w.step_forces(sites, steps=30)
    np.testing.assert_allclose(sum(f.values()), 0, atol=1.0e-12)
    w.restore(save)
    total = np.zeros((1, 3))
    for _ in range(30):
        w.step()
        for hit in w.contacts:
            total += hit.impulse * ((hit.receiver == sites[0]) - (hit.other == sites[0]))
    np.testing.assert_allclose(total / (30 * w.dt), f[sites[0]])
    with pytest.raises(ValueError):
        w.step_forces(["unknown"])


def test_patch_projection_with_mixed_sliding_and_twisting():
    from robophysics._batch_contact import _project_patch

    # Construct trials from a known constrained optimum and multiplier.
    # Include a sticking lane and a contact with no normal load.
    kt = np.array([2.0, 1.0, 7.0, 0.1, 4.0])
    ks = np.array([3.0, 4.0, 0.5, 8.0, 1.0])
    lam = np.array([0.0, 0.25, 0.02, 3.0, 0.0])
    slide = np.array([0.3, 0.6, 0.8, 0.6, 0.0])
    spin = np.array([0.4, -0.8, 0.6, 0.8, 0.0])
    trial = slide * (1 + lam / kt)
    twist = spin * (1 + lam / ks)
    trial[-1], twist[-1] = 1, -2
    scale, turn = _project_patch(np, trial, twist, kt, ks, np.array([1.0, 1.0, 1.0, 1.0, 0.0]))
    np.testing.assert_allclose(scale * trial, slide, atol=1e-12, rtol=0)
    np.testing.assert_allclose(turn, spin, atol=1e-12, rtol=0)
