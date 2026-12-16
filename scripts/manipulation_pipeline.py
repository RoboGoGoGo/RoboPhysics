"""Check a matched gripper trial across four installed packages, including learner input."""

import argparse
import json
from pathlib import Path

import numpy as np
from robogogogo.workbench.contracts import TaskConfig
from robogogogo.workbench.episodes import EpisodeWriter
from robogogogo.workbench.robophysics_backend import PhysicsEnvironment
from robogogogo.workbench.robophysics_backend import replay as verify_episode
from robogogogo_sdk.datasets import canonical_contract, contract_hash
from robopolicy.artifacts import sha256
from robopolicy.data import load_frames
from roboscenario.physics import collect
from roboscenario.physics import replay as verify_batch

from robophysics.tasks import example
from robophysics.viewer import export


def episode(root, task, seed, effort, split):
    # One lane keeps the sensor noise streams and batch dimensions identical.
    name = f"{split}-{effort:g}N"
    actions = np.full((task.max_steps, 1, 1), effort, dtype=float)
    directory = root / name
    collect(directory, task, worlds=1, seed=seed, actions=actions)
    verify_batch(directory)
    env = PhysicsEnvironment(task)
    first = env.reset(seed)
    policy = {"name": "constant", "runtime": {"effective_instruction": task.instruction}}
    writer = EpisodeWriter(root, env.spec, first, seed=seed, policy=policy)
    path = root / (name + ".zip")
    try:
        with np.load(directory / "trajectory.npz", allow_pickle=False) as data:
            for i in range(task.max_steps + 1):
                if i == 0:
                    obs = first
                else:
                    command = data["action"][i - 1, 0]
                    result = env.step(command)
                    obs = result.observation
                    np.testing.assert_equal(result.reward, data["reward"][i - 1, 0])
                    np.testing.assert_equal(result.success, bool(data["success"][i - 1, 0]))
                    writer.append(command, result)
                np.testing.assert_array_equal(obs.state, data["state"][i, 0])
                np.testing.assert_array_equal(obs.images["front"], data["camera_0_rgb"][i])
                np.testing.assert_equal(obs.timestamp, data["timestamp"][i])
        writer.save(path, end_reason="limit")
        contract = canonical_contract(env.spec.to_dict())
    finally:
        writer.close()
        env.close()
    verify_episode(path)
    export(root / (name + ".html"), task.to_dict(), actions[:, 0], seed=seed)
    row = {
        "path": path.name,
        "sha256": sha256(path),
        "steps": task.max_steps,
        "instruction": task.instruction,
        "success": result.success,
        "split": split,
        "layout_seed": seed,
    }
    return contract, row


def check(root):
    root.mkdir(parents=True, exist_ok=False)
    task = TaskConfig.from_dict(dict(example("gripper"), max_steps=10))
    rows = []
    # These split labels exercise loader behavior only. The layout is fixed.
    for split, seed, drive in [("train", 7, 4.0), ("validation", 11, 4.05)]:
        for effort in (drive, 0.0):
            contract, row = episode(root, task, seed, effort, split)
            if row["success"] != (effort > 0):
                raise ValueError(f"Unexpected physical outcome for {row['path']}")
            rows.append(row)
    manifest = {
        "schema": "robopolicy-dataset-v1",
        "complete": True,
        "camera": "front",
        "contract": contract,
        "contract_sha256": contract_hash(contract),
        "episodes": rows,
        "purpose": "Fixed-layout interoperability check only",
    }
    (root / "dataset.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    processor = None
    for split in ("train", "validation"):
        frames, processor, _ = load_frames(root, split=split, processor=processor)
        success = next(r for r in rows if r["split"] == split and r["success"])
        with np.load(
            (root / success["path"]).with_suffix("") / "trajectory.npz", allow_pickle=False
        ) as data:
            np.testing.assert_array_equal(
                frames["action"].numpy(), data["action"][:, 0].astype("float32")
            )
            np.testing.assert_array_equal(
                frames["state"].numpy(), data["state"][:-1, 0].astype("float32")
            )
            np.testing.assert_array_equal(
                frames["rgb"].numpy(), data["camera_0_rgb"][:-1].transpose(0, 3, 1, 2)
            )
        print(split, "verified", len(frames["action"]), "successful transitions")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    check(parser.parse_args().output)
