"""Functional and continuum physics, experimental data and accelerator checks."""

import hashlib

import numpy as np

from benchmarks import column, flow, reliability, rubber
from robophysics import objects
from robophysics.fill import make_station
from robophysics.flow import Fluid
from robophysics.functional import Battery, Circuit, Machine, Resistor, Tank, ThermalMass, Valve
from robophysics.world_batch import WorldBatch

COLUMN_SHA256 = "5aaea22f20d8e2676727e5ad8dda654321101659663ead2a6151957ead8c8355"


def refinement(check):
    """Refine dt from 20 to 2.5 ms for a spring, motor, thermal bath and tank."""
    results = reliability.convergence()
    check.details.update(dt_s=[0.02, 0.01, 0.005, 0.0025], absolute_errors=results)
    for name, limit in zip(
        ("spring_m", "drive_m_s", "cooling_K", "head_m"), (0.003, 0.001, 0.012, 0.0001), strict=True
    ):
        values = np.array(results[name])
        check.error(name, values[-1], limit)
        check.error(name + "_ratio", values[1:] / values[:-1], 0.56)


def actuator(check):
    """Compare a powered rotary drive to the continuous viscous-load solution."""
    # The sphere has J=2*m*r^2/5. R includes the battery and closed contact.
    dt = 0.001
    inertia = 0.4 * 0.5 * 0.1**2
    resistance = 1.0 + 0.1 + 0.05
    drag = 0.002 + 0.05**2 / resistance
    tau = inertia / drag
    check.details.update(dt_s=dt, steps=1000, time_constant_s=tau)
    for label, load in (("free", 0.0), ("loaded", 0.15)):
        drive = objects.motor(radius=0.1)
        drive["shaft"].effort = -load
        drive["switch"].closed = True
        machine = drive.machine()
        steady = (0.05 * 6 / resistance - load) / drag
        errors = []
        for i in range(1000):
            machine.step(dt)
            # Circuit uses the beginning-of-step shaft speed.
            current = (6 - 0.05 * steady * (1 - np.exp(-i * dt / tau))) / resistance
            speed = steady * (1 - np.exp(-(i + 1) * dt / tau))
            errors.append([drive["shaft"].v - speed, drive["coil"].current - current])
        speed_error, current_error = np.array(errors).T
        check.error(label + "_speed_rad_s", speed_error, 0.02)
        check.error(label + "_current_A", current_error, 0.001)


def pressure(check):
    """Apply zero, positive and reversed pressure across a partially open orifice."""
    errors = []
    for applied in (-5000.0, -981.0, 0.0, 4000.0):
        # Level difference 0.1 m adds 981 Pa to the external pressure.
        for opening in (0.0, 0.3, 1.0):
            a = Tank(0.01, 0.01, 0.002, pressure=applied)
            b = Tank(0.01, 0.01, 0.001)
            valve = Valve(a, b, 2e-5, opening=opening, discharge=0.6)
            dp = applied + 981.0
            expected = 0.6 * opening * 2e-5 * np.sign(dp) * np.sqrt(2 * abs(dp) / 1000)
            Machine(valve).step(0.01)
            errors.append(
                [valve.flow - expected, (b.volume - 0.001) / 0.01 - expected, a.mass + b.mass - 3]
            )
    check.details.update(cases=len(errors))
    for key, error, limit in zip(
        ("flow_m3_s", "volume_rate_m3_s", "mass_kg"),
        np.array(errors).T,
        (1e-12, 1e-12, 1e-10),
        strict=True,
    ):
        check.error(key, error, limit)


def circuit(check):
    """Series-parallel circuit with internal resistance and a calorimeter."""
    heat = ThermalMass(20, 300)
    source = Battery(12, 40, 1, thermal=heat)
    r1 = Resistor("+", "branch", 1, thermal=heat)
    r2 = Resistor("branch", "-", 3, thermal=heat)
    r3 = Resistor("+", "-", 4, thermal=heat)
    m = Machine(Circuit(source, r1, r2, r3))
    peak = []
    for i in range(100):
        m.step(0.01)
        t = (i + 1) * 0.01
        peak.append(
            [
                source.current - 4,
                source.terminal_voltage - 8,
                r1.current - 2,
                source.current - r2.current - r3.current,
                source.charge - (40 - 4 * t),
                heat.temperature - (300 + 48 * t / 20),
            ]
        )
    for name, values in zip(
        ("supply_A", "terminal_V", "branch_A", "junction_A", "charge_C", "heat_K"),
        np.array(peak).T,
        strict=True,
    ):
        check.error(name, values, 1e-9)


def inventories(check):
    result = reliability.endurance(1000 if check.quick else 100000)
    check.details.update(steps=result["steps"], seconds=result["seconds"], dt_s=0.01)
    for name, limit in (
        ("max_electrothermal_J", 1e-6),
        ("max_water_kg", 1e-8),
        ("max_mixing_kg_K", 1e-5),
        ("max_spring_gain_J", 1e-12),
    ):
        check.error(name, result[name], limit)
    check.error(
        "remaining_charge_C",
        result["final_charge_C"] - max(0.0, 100 - 0.02 * result["steps"]),
        1e-9,
    )


def shear_wave(check):
    result = flow.trial(16, 100, "cpu")
    check.details.update(result)
    check.error("velocity_m_s", result["max_velocity_error_m_s"], 0.0003)
    check.error("mass_relative", result["mass_relative_error"], 1e-10)


def heater_data(check):
    result = reliability.measured(check.data_dir / "tclab_dyn_data1.txt")
    check.details.update(result)
    check.error("held_out_rmse_K", result["test_rmse_K"], 1.0)
    check.error("held_out_peak_K", result["test_peak_K"], 2.0)


def rubber_data(check):
    rows = list(rubber.report(rubber.measurements(check.data_dir / "treloar-source.pdf")))
    check.details.update(sha256=rubber.SOURCE, results=rows)
    for mode, limit in (("biaxial", 1.0), ("planar", 0.5)):
        row = next(
            r
            for r in rows
            if r["mode"] == mode and r["model"] == "Gent" and r["split"] == "held-out"
        )
        check.error(mode + "_rmse_MPa", row["rmse_MPa"], limit)


def column_data(check):
    source = (check.data_dir / "column.txt").read_bytes()
    if hashlib.sha256(source).hexdigest() != COLUMN_SHA256:
        raise ValueError("Expected the pinned PySPH column data")
    check.details.update(
        sha256=COLUMN_SHA256, sound_speed_m_s=10.0, cells_per_width=8, bed_drag=0.05
    )
    for case, name in ((1, "calibration"), (2, "held_out")):
        result = column.evaluate(case, column.measurements(source, case), 8, 10.0, 0.05)
        check.details[name] = {
            k: result[k] for k in ("samples", "width_m", "rmse_m", "max_relative_error")
        }
        check.error(name + "_relative_mae", result["relative_mae"], 0.05 if case == 1 else 0.1)
        check.error(name + "_peak_volume_drift", result["peak_volume_drift"], 0.05)


def cuda_flow(check):
    import torch

    from robophysics.cuda_flow import CudaFluid

    shape = (16, 12, 8)
    u = np.random.default_rng(107).uniform(-0.1, 0.1, (*shape, 3))
    args = (shape, 0.01, 0.001, 1.2, 0.003, u)
    cpu = Fluid(*args)
    steps = 20 if check.quick else 100
    for _ in range(steps):
        cpu.step()
    density, velocity = cpu.fields()
    check.details.update(device=torch.cuda.get_device_name(), seed=107, steps=steps, grid=shape)
    for precision, limit in (("float32", 2e-5), ("float64", 2e-11)):
        gpu = CudaFluid(*args, precision=precision)
        for _ in range(steps):
            gpu.step()
        rho, v = gpu.fields()
        check.error(precision + "_density_kg_m3", rho - density, limit)
        check.error(precision + "_velocity_m_s", v - velocity, limit)


def cuda_station(check):
    """Sample coupled robot contact, drive, pump and scale on every lane."""
    import torch

    example = make_station()
    n = 32 if check.quick else 512
    cpu = WorldBatch(example, n)
    gpu = WorldBatch(example, n, device="cuda")
    gpu.capture()
    check.details.update(
        device=torch.cuda.get_device_name(),
        worlds=n,
        dt_s=example.dt,
        model=example.model_id,
        sample_interval_steps=10,
    )
    efforts = np.resize([0.10, 0.16, 0.0, 0.05], n)[:, None]
    chunks = 20 if check.quick else 60
    peak = {}
    delivered = 0.0
    for i in range(chunks):
        action = {"arm.effort": efforts if i < chunks // 2 else -efforts}
        a = cpu.step(action, steps=10)
        b = gpu.step(action, steps=10)
        for k, value in a.items():
            other = b[k].cpu().numpy()
            diff = abs(value.astype(float) - other.astype(float))
            peak[k] = float(np.maximum(peak.get(k, 0.0), diff.max()))
        delivered = max(delivered, float(a["tank.1.volume"].max()))
    check.details.update(steps=chunks * 10, peak_transferred_m3=delivered)
    if delivered <= 0.0:
        raise AssertionError("No transfer during coupled parity test")
    for k, error in peak.items():
        check.error(k, error, 0.0 if a[k].dtype.kind == "b" else 1e-8)
