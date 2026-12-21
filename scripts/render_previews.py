"""Path trace the seed-42 Studio cards from the archived control sequences."""

import argparse
import json
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[1]
CARDS = ROOT / "robophysics/viewer_data/previews"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--blender", default="blender")
    parser.add_argument("--bpy", help="Python with Blender 4.5 bpy, instead of a Blender executable")
    parser.add_argument("--out", type=Path, required=True, help="Fresh output directory")
    parser.add_argument("examples", nargs="*")
    args = parser.parse_args()
    frames = json.loads((CARDS / "frames.json").read_bytes())
    renderer = ROOT.parent / "roboassets/tools/render_lab.py"
    command = [args.bpy] if args.bpy else [
        args.blender, "-b", "--factory-startup", "--python-exit-code", "1", "-P"
    ]
    args.out.mkdir(parents=True, exist_ok=True)
    with ZipFile(ROOT / "docs/replays.zip") as archive:
        if set(archive.namelist()) != {f"{name}.html" for name in frames}:
            raise ValueError("Replay and preview catalogs differ")
        for name in args.examples or frames:
            step = frames[name]
            with TemporaryDirectory() as tmp:
                page = Path(tmp) / f"{name}.html"
                page.write_bytes(archive.read(page.name))
                mesh = page.with_suffix(".json")
                subprocess.run(
                    ["node", ROOT / "scripts/export_frame.cjs", page, str(step), mesh], check=True
                )
                target = args.out / f"{name}.jpg"
                subprocess.run([*command, renderer, "--", mesh, target, "--gallery"], check=True)


if __name__ == "__main__":
    main()
