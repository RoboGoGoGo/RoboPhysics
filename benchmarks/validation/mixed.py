"""Reference balances, refinement and throughput across coupled World solvers."""

from time import perf_counter

import numpy as np

from robophysics.bonded import BondedMaterial
from robophysics.contact import LinkBox
from robophysics.elastic import Elastic, SoftBody
from robophysics.experiments import sliders
from robophysics.fixture import Fixture
from robophysics.functional import Machine
from robophysics.link_geometry import LinkMesh, round_link
from robophysics.liquid import Liquid
from robophysics.rigid import Body
from robophysics.scene import Fixed, StaticScene
from robophysics.sheet import Material, Sheet
from robophysics.world import World

ZERO = (0, 0, 0)
DT = 1e-4


def _block():
    return SoftBody.block(
        (0.04,) * 3,
        (2,) * 3,
        Elastic(700, 16000, 45000),
        origin=(-0.02, -0.02, 0),
        split="alternating",
    )


def _sheet(height):
    return Sheet(
        [[-0.1, -0.1, height], [0.1, -0.1, height], [0, 0.2, height]],
        [[0, 1, 2]],
        Material(1, 0.001, 1000, 0.005),
    )


def surface_impact(check):
    """Two equal-mass sheets with uniform relative velocity and zero rebound."""
    for label, speed in [("slow", 0.02), ("fast", 0.6)]:
        a, b = _sheet(0.001), _sheet(0)
        a.v[:, 2] = -speed
        w = World(
            dt=DT, gravity=ZERO, materials={"a": a, "b": b}, material_contacts=[("a", "b", 0)]
        )
        out = w.step()
        check.error(
            label + "_velocity_m_s",
            np.r_[out["material.a.velocity"][:, 2], out["material.b.velocity"][:, 2]] + speed / 2,
            1e-9,
        )
        check.error(
            label + "_impulse_Ns",
            out["material.contact_impulses"][0] - [0, 0, a.mass.sum() * speed / 2],
            1e-11,
        )


def sliding_impact(check):
    """An unpinned sheet and a sliding tool must exchange equal and opposite torques."""
    for label, shape in [
        ("sphere", {"radius": 0.005}),
        ("box", {"half_extents": (0.01, 0.01, 0.005)}),
    ]:
        film = _sheet(0)
        body = Body(0.1, [0, 0, 0.0055], friction=0.25, **shape)
        body.velocity[:] = [0.3, 0, -0.2]
        w = World(dt=DT, gravity=ZERO, bodies=[body], materials={"film": film}, iterations=40)
        out = w.step()
        impulse = out["material.film.body_impulses"][0]
        momentum = body.mass * out["body.0.velocity"]
        initial = body.mass * body.velocity
        velocity = out["material.film.velocity"]
        check.error(label + "_linear_Ns", momentum - initial + film.mass @ velocity, 1e-11)
        angular = (
            out["body.0.angular_momentum"]
            + np.cross(out["body.0.position"], momentum)
            + film.mass @ np.cross(out["material.film.position"], velocity)
        )
        check.error(label + "_angular_Nms", angular - np.cross(body.position, initial), 1e-11)
        # Require real sliding contact even if a missing collision would conserve momentum.
        expected = 0.2 / (1 / body.mass + 1 / film.mass.sum())
        check.error(label + "_impulse_Ns", impulse - expected * np.array([-0.25, 0, 1]), 1e-9)
        energy = (
            momentum @ momentum / body.mass
            + np.sum(out["body.0.angular_momentum"] ** 2 / body.inertia)
            + film.mass @ (velocity**2).sum(1)
        ) / 2
        check.error(
            label + "_kinetic_gain_J", max(energy - initial @ initial / (2 * body.mass), 0), 1e-12
        )


def press(check):
    """Refine the pad-on-table experiment over a fixed physical interval."""
    duration = 0.002 if check.quick else 0.01
    compression, impulses, peak = [], [], []
    for scale in (1, 2, 4):
        dt = DT / scale
        pad = _block()
        w = World(
            dt=dt,
            arm=sliders([0], [[0, 0, 1]], [0.1], gravity=0),
            q=[0.045],
            spheres=[LinkBox(1, ZERO, (0.025, 0.025, 0.005))],
            materials={"pad": pad},
            scene=StaticScene([Fixed((0, 0, -0.01), half_extents=(0.1, 0.1, 0.01))]),
            iterations=12,
        )
        impulse = 0.0
        errors = []
        for k in range(round(duration / dt)):
            out = w.step({"arm.effort": [-2.0]})
            impulse += out["material.pad.fixed_impulses"][0, 2]
            p = pad.mass @ out["material.pad.velocity"][:, 2] + 0.1 * out["arm.v"][0]
            errors.append(abs(p + impulse + 2 * dt * (k + 1)))
        peak.append(max(errors))
        compression.append(float(0.045 - out["arm.q"][0]))
        impulses.append(float(impulse))
    check.details.update(
        duration_s=duration,
        dt_s=[DT, DT / 2, DT / 4],
        compression_m=compression,
        support_impulse_Ns=impulses,
    )
    check.error("momentum_Ns", peak, 1e-9)
    check.error("compression_refinement_m", np.diff(compression), 5e-6)
    check.error("support_refinement_Ns", np.diff(impulses), 1e-6)
    check.error("missing_support", int(max(impulses) >= 0), 0)


def tools(check):
    """Compare a free slide's momentum gain to the loss on one APIC grid."""
    center = (0.06, 0.06, 0.06)
    for label, tool in [
        ("box", LinkBox(1, center, (0.025, 0.025, 0.015))),
        ("mesh", LinkMesh(1, round_link(0.026, 0.03, capsule=False, sides=12), origin=center)),
        (
            "fixture",
            Fixture([Fixed(center, half_extents=(0.025, 0.025, 0.015))], [0.1], (0, 0, 1), (-1, 1)),
        ),
    ]:
        water = Liquid([[0.07, 0.06, 0.077]], 0.005**3, (14,) * 3, 0.01)
        water.v[:, 2] = -0.4
        if label == "fixture":
            w = World(Machine(fixtures=[tool]), dt=DT, liquid=water, gravity=ZERO)
            speed = w.step()["fixture.0.v"]
        else:
            w = World(
                dt=DT, arm=sliders([0], [[0, 0, 1]], [0.1], gravity=0), spheres=[tool], liquid=water
            )
            speed = w.step()["arm.v"][0]
        check.details[label + "_tool_impulse_Ns"] = float(0.1 * speed)
        check.error(label + "_missing_transfer", int(speed >= 0), 0)
        check.error(
            label + "_momentum_Ns",
            0.1 * speed + water.mass * (w.observe()["liquid.velocity"][0, 2] + 0.4),
            1e-12,
        )


def adaptive(check):
    """Cross the acoustic limit with nonzero particle speed."""
    water = Liquid([[0.06, 0.06, 0.06]], 0.005**3, (14,) * 3, 0.01)
    water.v[:, 0] = 1.0
    dt = 0.4 * water.dx / water.sound_speed
    w = World(dt=dt, liquid=water)
    out, count = w.step_adaptive()
    ref = World(dt=dt / 2, liquid=water).step(steps=2)
    check.error("substeps", count - 2, 0)
    check.error("clock_s", w.time - dt, 1e-15)
    check.error("position_m", out["liquid.position"] - ref["liquid.position"], 1e-12)
    check.error("velocity_m_s", out["liquid.velocity"] - ref["liquid.velocity"], 1e-12)


def _network():
    pad = _block()
    pad.pinned[:] = pad.x[:, 2] == 0
    nodes = BondedMaterial(
        [[-0.006, 0.001, 0.045], [0.006, 0.001, 0.045]],
        [[0, 1]],
        0.01,
        0.005,
        100,
        0.2,
        500,
        1,
        break_strain=0.001,
        particle_contacts=True,
    )
    return World(dt=DT, gravity=ZERO, material=nodes, materials={"pad": pad}, iterations=8)


def _trial(steps):
    # Pull for four steps, then keep pressing vertically.
    w = _network()
    w.step()
    w.reset()
    start = perf_counter()
    w.step({"material.force": [[-20, 0, -1], [20, 0, -1]]}, steps=4)
    out = w.step({"material.force": [[0, 0, -1], [0, 0, -1]]}, steps=steps - 4)
    return out, steps / (perf_counter() - start)


def fracture(check):
    steps = 12 if check.quick else 64
    out, rate = _trial(steps)
    check.details.update(steps=steps, steps_per_s=rate, loss_J=out["material.loss"].tolist())
    check.error("unbroken_bonds", out["material.intact"], 0)
    check.error("missing_loss", int(out["material.loss"][0] <= 0), 0)
    check.error("lost_contact", int(out["material.pad.node_impulses"][:, 2].sum() <= 0), 0)


def parallel_fracture(check):
    """Time the same two commands on device and compare every terminal lane."""
    import torch

    from robophysics.cuda_mixed import CudaMixed

    steps = 12 if check.quick else 64
    ref, _ = _trial(steps)
    check.details.update(
        device=torch.cuda.get_device_name(),
        steps=steps,
        precision="float64",
        graph_capture=True,
        rates={},
    )
    for size in [32] if check.quick else [32, 256, 1024]:
        batch = CudaMixed(_network(), size)
        batch.capture()
        load = batch.nodes["material.force"]
        torch.cuda.synchronize()
        start = perf_counter()
        load[:, :, 2] = -1
        load[:, 0, 0] = -20
        load[:, 1, 0] = 20
        for i in range(steps):
            if i == 4:
                load[:, :, 0] = 0
            batch.step(check=False)
        torch.cuda.synchronize()
        check.details["rates"][str(size)] = size * steps / (perf_counter() - start)
        check.error(f"{size}_invalid", batch.invalid.cpu().numpy(), 0)
        for key, tensor, tol in [
            ("material.position", batch.nodes["material.position"], 1e-9),
            ("material.intact", batch.nodes["material.intact"], 0),
            ("material.loss", batch.nodes["material.loss"], 1e-10),
            ("material.pad.position", batch.x, 1e-9),
            ("material.pad.velocity", batch.v, 1e-7),
            ("material.pad.node_impulses", batch.node_impulses, 1e-9),
        ]:
            check.error(f"{size}_{key}", tensor.cpu().numpy() - ref[key], tol)


def parallel_press(check):
    """Compare light and heavy presses, including lanes in a partial warp."""
    import torch

    from robophysics.contact import Sphere
    from robophysics.cuda_mixed import CudaMixed

    pad = _block()
    pad.pinned[:] = pad.x[:, 2] == 0
    world = World(
        dt=DT,
        arm=sliders([0], [[0, 0, 1]], [0.1], 0),
        q=[0.045],
        v=[0.0],
        spheres=[Sphere(1, (0.005, 0.003, 0), 0.005)],
        materials={"pad": pad},
        iterations=8,
    )
    size, steps = 65, 8 if check.quick else 64
    batch = CudaMixed(world, size)
    batch.capture()
    loads = [-1.0, -4.0]
    for lane, force in enumerate(loads):
        batch.effort[lane::2] = force
    for _ in range(steps):
        batch.step(check=False)
    check.details.update(
        steps=steps, device=torch.cuda.get_device_name(), lanes=size, loads_N=loads
    )
    check.error("invalid", batch.invalid.cpu().numpy(), 0)
    for lane, force in enumerate(loads):
        world.reset()
        ref = world.step({"arm.effort": [force]}, steps=steps)
        check.error(f"{lane}_no_load", int(ref["material.pad.probe_impulses"][0, 2] <= 0), 0)
        for key, tensor, tol in [
            ("arm.q", batch.q, 1e-9),
            ("arm.v", batch.v_joint, 1e-7),
            ("material.pad.velocity", batch.v, 1e-7),
            ("material.pad.probe_impulses", batch.probe_impulses, 1e-9),
        ]:
            check.error(f"{lane}_{key}", tensor[lane::2].cpu().numpy() - ref[key], tol)


def parallel_fragments(check):
    """Push two halves together while the neighboring lanes remain intact."""
    import torch

    from robophysics.cuda_elastic import CudaElastic

    sizes = [(2, 2, 2)] if check.quick else [(2, 2, 2), (4, 3, 3), (8, 4, 4)]
    steps, lanes = (8, 4) if check.quick else (32, 16)
    dt = 1e-5
    check.details.update(
        device=torch.cuda.get_device_name(),
        steps=steps,
        lanes=lanes,
        precision="float64",
        graph_capture=True,
        cases=[],
    )
    for dims in sizes:
        b = SoftBody.block((0.04,) * 3, dims, Elastic(700, 16000, 45000)).with_fracture(1e8)
        side = np.sign(b.rest[b.cells, 0].mean(1) - 0.02)
        cut = np.diff(side[b.fracture.cells], axis=1).ravel() != 0
        count = len(b.cells)
        torch.cuda.synchronize()
        baseline = torch.cuda.memory_allocated()
        torch.cuda.reset_peak_memory_stats()
        batch = CudaElastic(b, lanes, dt, gravity=ZERO, precision="float64")
        sign = torch.as_tensor(side.repeat(4), device=batch.device)
        batch.fracture.intact[::2] = torch.as_tensor(~cut, device=batch.device)
        batch.x[::2, :, 0] += sign * 1.5e-6
        batch.v[::2, :, 0] = -sign * 0.1
        batch.capture()
        torch.cuda.synchronize()
        start = perf_counter()
        for _ in range(steps):
            batch.step(check=False)
        torch.cuda.synchronize()
        elapsed = perf_counter() - start
        peak = torch.cuda.max_memory_allocated() - baseline
        check.details["cases"].append(
            {
                "tetrahedra": count,
                "world_steps_per_s": lanes * steps / elapsed,
                "peak_allocated_bytes": peak,
                "fragment_capacity": batch.fracture.capacity,
                "final_max_candidates": int(batch.fracture.candidate_count.max()),
            }
        )
        check.error(f"{count}_invalid", batch.invalid.cpu().numpy(), 0)
        check.error(f"{count}_rest_m", batch.x[1::2].cpu().numpy() - b.x, 1e-12)
        check.error(f"{count}_momentum_N_s", (batch.v * batch.mass).sum(1).cpu().numpy(), 1e-10)
        check.error(f"{count}_damage", batch.fracture.intact[::2].cpu().numpy() - (~cut), 0)
        # A moving contact patch can leave the original midplane. Measure
        # relative separation between matching points on the two sides.
        a, c = b.fracture.links[cut].reshape(-1, 2).T
        position = batch.x[::2, :, 0].cpu().numpy()
        gap = (position[:, a] - position[:, c]) * side.repeat(4)[a]
        check.error(f"{count}_overlap_m", np.minimum(gap, 0.0), 1e-8)
        del batch, sign
