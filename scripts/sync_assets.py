"""Copy or check the offline RoboAssets snapshot used by the simulator and Studio."""

import argparse
import hashlib
import json
from pathlib import Path

from roboassets import lab_models

ROOT = Path(__file__).resolve().parents[1] / "robophysics"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    resources = lab_models.resources()
    tasks = {p.stem: p for p in (ROOT / "tasks_data").glob("*.json")}
    if tasks.keys() != set(lab_models.names()):
        raise ValueError("RoboAssets and RoboPhysics scene identifiers differ")
    for name, path in tasks.items():
        # Keep raw task files self-contained for third-party clients.
        scene = json.loads(path.read_bytes())["kwargs"]["scene"]
        model = lab_models.load(name)
        if scene.get("model") != model.get("model") or (
            "parts" in model and scene.get("experiment") != name
        ):
            raise ValueError(f"Check the standalone task against RoboAssets: {name}")
    for name, data in resources.items():
        path = ROOT / name
        if args.check:
            if path.read_bytes() != data:
                raise ValueError(f"Stale RoboAssets export: {path}")
        else:
            path.write_bytes(data)
        print(hashlib.sha256(data).hexdigest(), name)
    print(len(tasks), "models")


if __name__ == "__main__":
    main()
