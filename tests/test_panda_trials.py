# Copyright 2026 RoboGoGoGo contributors. SPDX-License-Identifier: Apache-2.0
# Adapted from RoboScenario 319bbc3, tests/test_panda_physics.py
import numpy as np
import pytest

from robophysics.panda_trials import STEPS, audit, layout, measure, plan, teacher


def test_paired_actions_and_split():
    cases = plan(11, 2, 3)
    assert cases == plan(11, 2, 3)
    assert {c["split"] for c in cases} == {"train", "test"}
    assert len({tuple(c["layout"]["xy"]) for c in cases}) == 5
    assert {np.sign(c["layout"]["targets"]["blue"][1]) for c in cases} == {-1, 1}
    scene = cases[0]["layout"]
    blue, orange = (teacher(scene, goal, {}, 0.36) for goal in ("blue", "orange"))
    assert blue.shape == (STEPS, 4)
    np.testing.assert_equal(blue[:38], orange[:38])
    assert np.max(abs(blue - orange)) > 0.15


def test_camera_fields_are_aligned_and_bound_to_the_start():
    from robophysics.panda_trials import OBS, _verify_camera, start_hash

    shape = (STEPS + 1, 3, 3)
    data = {field: np.zeros(1) for field in OBS}
    data.update(rgb=np.zeros((*shape, 3), np.uint8), depth=np.ones(shape, np.float32))
    with pytest.raises(ValueError, match="missing camera"):
        _verify_camera(data, 3, "sample", 2)
    data["instance"] = np.ones(shape, np.uint16)
    _verify_camera(data, 3, "sample", 2)
    original = start_hash(data)
    data["instance"][0, 1, 1] = 11
    assert start_hash(data) != original
    with pytest.raises(ValueError, match="invalid camera"):
        _verify_camera(data, 3, "sample", 2)
    _verify_camera(data, 3, "sample", 3)
    data["instance"][0, 1, 1] = 1
    data["depth"][0, 1, 1] = 0
    assert start_hash(data) != original
    with pytest.raises(ValueError, match="invalid camera"):
        _verify_camera(data, 3, "sample", 2)


def test_trajectory_alone_determines_outcome():
    scene = layout(10)
    target = [*scene["targets"]["blue"], 0.385]
    start = [*scene["xy"], 0.385]
    arrays = {
        "object": np.tile(target, (STEPS + 1, 1)),
        "q": np.zeros((STEPS + 1, 9)),
        "forces": np.zeros((STEPS + 1, 4)),
        "tcp": np.tile([0.0, 0.0, 0.46], (STEPS + 1, 1)),
        "velocity": np.zeros((STEPS + 1, 3)),
    }
    arrays["object"][0] = start
    arrays["forces"][-6:, 2] = 1.0
    assert not measure(arrays, scene, "blue", 0.36)["success"]
    arrays["object"][1:8, 2] += 0.08
    arrays["forces"][1:8, :2] = 4.0
    assert measure(arrays, scene, "blue", 0.36)["success"]
    loads = np.zeros((STEPS + 1, 17, 4))
    loads[:, 13, 0] = arrays["forces"][:, 0]
    loads[:, 15, 0] = arrays["forces"][:, 1]
    assert measure(dict(arrays, link_loads=loads), scene, "blue", 0.36)["success"]
    for channel in range(4):
        altered = loads.copy()
        altered[4, 8, channel] = 0.1
        assert not measure(dict(arrays, link_loads=altered), scene, "blue", 0.36)["success"]
    assert not measure(arrays, scene, "orange", 0.36)["success"]
    assert not measure(arrays, scene, "still", 0.36)["success"]
    arrays["forces"][-1, 0] = 2.0
    assert not measure(arrays, scene, "blue", 0.36)["success"]


def test_rejects_split_tampering(tmp_path):
    import json

    from robophysics.panda_trials import GOALS, SCHEMA

    cases = plan(2, 1, 1)
    cases[1]["layout"] = cases[0]["layout"]
    cfg = {
        "goals": GOALS,
        "steps": STEPS,
        "schema": SCHEMA,
        "cases": cases,
        "dt": 0.002,
        "floor": 0.36,
        "substeps": 20,
        "iterations": 24,
    }
    (tmp_path / "manifest.json").write_text(json.dumps({"config": cfg, "episodes": {}}))
    with pytest.raises(ValueError, match="schedule"):
        audit(tmp_path)


def test_object_and_destination_swaps_are_independent():
    sides = set()
    for seed in range(4):
        scene = layout(seed, revision=3)
        sides.add((scene["xy"][0] < scene["green"]["xy"][0], scene["targets"]["blue"][1] < 0))
        red, green, orange = (
            teacher(scene, g, {}, 0.36) for g in ("red-blue", "green-blue", "green-orange")
        )
        np.testing.assert_array_equal(green[:38], orange[:38])
        np.testing.assert_array_equal(green[38:], red[38:])
        assert abs(red[0, 0] - green[0, 0]) > 0.08
    assert len(sides) == 4


def test_reject_concurrent_duplicate_writers_before_startup(tmp_path):
    from robophysics.panda_trials import collect

    cases = plan(2, 1, 1, revision=3)
    dest = tmp_path / "episodes"
    with pytest.raises(ValueError, match="distinct"):
        collect(dest, [cases[0], cases[0]], 128, workers=2)
    with pytest.raises(ValueError, match="positive"):
        collect(dest, cases, 128, workers=0)
    assert not dest.exists()


def test_manifest_binds_pad_model_and_resume(tmp_path, monkeypatch):
    import json

    from robophysics import panda_trials as panda

    seen = []

    def capture(*args, pad_model, substeps, workcell, rotation_method):
        assert rotation_method == "midpoint"
        seen.append((pad_model, substeps))
        return []

    monkeypatch.setattr(panda, "rendered_trials", capture)
    cases = plan(2, 1, 1, revision=3)
    with pytest.raises(ValueError, match="frequency"):
        panda.collect(tmp_path, cases, 128, physics_hz=501)
    panda.collect(tmp_path, cases, 128, compliant_pads=True, physics_hz=1000)
    assert seen == [(panda.PAD_MODEL, 40)]
    with pytest.raises(ValueError, match="identical"):
        panda.collect(tmp_path, cases, 128, resume=True, compliant_pads=True)
    with pytest.raises(ValueError, match="identical"):
        panda.collect(tmp_path, cases, 128, resume=True, physics_hz=1000)
    path = tmp_path / "manifest.json"
    doc = json.loads(path.read_text())
    assert doc["config"]["dt"] == 0.001
    assert doc["config"]["rotation_method"] == "midpoint"
    altered = json.loads(path.read_text())
    altered["config"]["rotation_method"] = "unknown"
    path.write_text(json.dumps(altered))
    with pytest.raises(ValueError, match="contract"):
        audit(tmp_path)
    path.write_text(json.dumps(doc))
    altered = json.loads(path.read_text())
    altered["config"]["substeps"] = 20
    path.write_text(json.dumps(altered))
    with pytest.raises(ValueError, match="contract"):
        audit(tmp_path)
    path.write_text(json.dumps(doc))
    altered = json.loads(path.read_text())
    altered["config"]["camera"]["eye"][0] += 0.01
    path.write_text(json.dumps(altered))
    with pytest.raises(ValueError, match="contract"):
        audit(tmp_path)
    doc["config"]["pad_compliance"]["damping"] = -1.0
    path.write_text(json.dumps(doc))
    with pytest.raises(ValueError, match="contract"):
        audit(tmp_path)


def test_reject_wrong_object_and_transient_disturbance():
    scene = layout(33, revision=3)
    count = STEPS + 1
    pos = np.tile([[*p["xy"], 0.385] for p in (scene, scene["green"])], (count, 1, 1))
    force = np.zeros((count, 2, 4))
    pos[1:8, 1, 2] += 0.08
    pos[8:, 1, :2] = scene["targets"]["blue"]
    force[1:8, 1, :2] = 4.0
    force[-6:, 1, 2] = 1.0
    arrays = {
        "body_position": pos,
        "body_forces": force,
        "body_rotation": np.tile(np.eye(3), (count, 2, 1, 1)),
        "body_velocity": np.zeros_like(pos),
        "object": pos[:, 0],
        "forces": np.zeros((count, 4)),
        "velocity": np.zeros((count, 3)),
        "q": np.zeros((count, 9)),
        "tcp": np.tile([0.0, 0.0, 0.46], (count, 1)),
    }
    assert measure(arrays, scene, "green-blue", 0.36)["success"]
    for goal in ("still", "red-blue", "green-orange"):
        assert not measure(arrays, scene, goal, 0.36)["success"]
    pos[3, 0, 1] += 0.002
    assert not measure(arrays, scene, "green-blue", 0.36)["success"]
    pos[3, 0, 1] -= 0.002
    force[9, 0, 3] = 0.1
    assert not measure(arrays, scene, "green-blue", 0.36)["success"]


def test_finite_patch_contract(tmp_path, monkeypatch):
    import json

    from robophysics import panda_trials as panda

    monkeypatch.setattr(panda, "rendered_trials", lambda *args, **kwargs: [])
    cases = plan(100, 2, 2)
    with pytest.raises(ValueError, match="one pad"):
        panda.collect(tmp_path, cases, 96, compliant_pads=True, finite_pads=True)
    panda.collect(tmp_path, cases, 96, finite_pads=True)
    with pytest.raises(ValueError, match="identical"):
        panda.collect(tmp_path, cases, 96, compliant_pads=True, resume=True)
    path = tmp_path / "manifest.json"
    doc = json.loads(path.read_text())
    model = doc["config"]["pad_compliance"]
    assert model["patch_radius"] == 0.002
    model["patch_radius"] = 0.02
    path.write_text(json.dumps(doc))
    with pytest.raises(ValueError, match="contract"):
        audit(tmp_path)


def test_three_way_layouts_and_reserved_pair(tmp_path, monkeypatch):
    import json

    from robophysics import panda_trials as panda

    cases = plan(800, 1, 1, revision=3, development=2)
    assert [c["split"] for c in cases] == ["train", "development", "development", "test"]
    assert [c["seed"] for c in cases] == [800, 801, 802, 803]
    assert plan(800, 2, 2) == plan(800, 2, 2, development=0)

    def capture(function, jobs, *args, **kwargs):
        for path, _, entry in jobs:
            yield path.stem, dict(entry, status="error", error="test fixture")

    monkeypatch.setattr(panda, "rendered_trials", capture)
    panda.collect(tmp_path, cases, 96, reserved_goal="red-blue")
    manifest = tmp_path / "manifest.json"
    doc = json.loads(manifest.read_text())
    assert doc["config"]["split_sizes"] == {"train": 1, "development": 2, "test": 1}
    assert len(doc["episodes"]) == 24
    for key, row in doc["episodes"].items():
        if key.endswith(("-weak", "-red-blue")) or row["case"] == "layout-803":
            assert row["split"] == "test"
        elif row["case"] == "layout-800":
            assert row["split"] == "train"
        else:
            assert row["split"] == "development"
    with pytest.raises(ValueError, match="identical"):
        panda.collect(tmp_path, cases, 96, resume=True, reserved_goal="red-orange")
    with pytest.raises(ValueError, match="Incomplete batch"):
        audit(tmp_path)
    doc["episodes"]["layout-801-red-blue"]["split"] = "development"
    manifest.write_text(json.dumps(doc))
    with pytest.raises(ValueError, match="inconsistent episode"):
        audit(tmp_path)
    doc["config"]["cases"][1]["split"] = "train"
    manifest.write_text(json.dumps(doc))
    with pytest.raises(ValueError, match="split sizes"):
        audit(tmp_path)


def test_reject_invalid_splits_before_creating_output(tmp_path):
    from robophysics.panda_trials import collect

    dest = tmp_path / "episodes"
    for development in (-1, True, 0.5):
        with pytest.raises(ValueError):
            plan(1, 1, 1, development=development)
    for revision, goal in [(2, "red-blue"), (3, "still"), (3, "green-purple")]:
        with pytest.raises(ValueError, match="pair"):
            collect(dest, plan(2, 1, 1, revision=revision), 96, reserved_goal=goal)
    cases = plan(3, 1, 1, development=1)
    cases[1], cases[2] = cases[2], cases[1]
    with pytest.raises(ValueError, match="schedule"):
        collect(dest, cases, 96)
    assert not dest.exists()
