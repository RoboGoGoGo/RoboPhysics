import numpy as np
import pytest
from test_rigid import jaws

from robophysics.bonded import BondedMaterial
from robophysics.contact import Sphere
from robophysics.world import World
from robophysics.world_batch import WorldBatch


def make(bonds):
    m = BondedMaterial(
        [[0, 0, 0], [0.009, 0, 0], [0.018, 0, 0]],
        bonds,
        0.02,
        0.005,
        100,
        0.2,
        500,
        1,
        break_strain=0.05,
        particle_contacts=True,
    )
    return World(
        arm=jaws()._replace(gravity=np.zeros(3)),
        dt=0.001,
        material=m,
        spheres=[Sphere(1, (-0.014, 0, 0), 0.01)],
    )


@pytest.mark.parametrize("device", ["cpu", "cuda"])
@pytest.mark.parametrize("bonds", [[], [[0, 1]]])
def test_contacts(device, bonds):
    if device == "cuda" and not pytest.importorskip("torch").cuda.is_available():
        pytest.skip("requires CUDA")
    w = make(bonds)
    b = WorldBatch(w, 3, device=device)
    if device == "cuda":
        b.capture()
    f = {"material.force": [[0, 0, 0], [0, 0.3, 0], [0, 0, 0]]}
    for n in (1, 6):
        x = w.step(f, steps=n)
        b.step(f, steps=n)
        p = x["material.particle_impulse"]
        np.testing.assert_allclose(p.sum(0), 0, atol=1e-14)
        if n == 1:
            assert (p[0, 0] == 0) == bool(bonds)
            assert p[2, 0] > 0
        np.testing.assert_allclose(
            0.08 * x["arm.v"][0] + 0.02 * x["material.velocity"][:, 0].sum(), 0, atol=1e-12
        )
        saved = b.state_dict()[0]
        for key, val in saved["state"].items():
            np.testing.assert_allclose(x[key], val, atol=1e-10)
        w.restore(saved)


def test_separated_fragments_recontact():
    w = make([[0, 1]])
    state = w.state_dict()
    state["state"]["material.position"][1][0] = 0.010
    w.restore(state)
    assert not w.step()["material.intact"][0]
    state = w.state_dict()
    state["state"]["material.position"][1][0] = 0.008
    w.restore(state)
    assert w.step()["material.particle_impulse"][0, 0] < 0
