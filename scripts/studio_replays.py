"""Rebuild the self-contained Studio replays from all packaged examples."""

from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

from robophysics.tasks import EXAMPLES
from robophysics.viewer import _DEMOS, export


def main():
    target = Path(__file__).resolve().parents[1] / "docs" / "replays.zip"
    with TemporaryDirectory(dir=target.parent) as folder:
        bundle = Path(folder) / target.name
        with ZipFile(bundle, "w") as archive:
            for name in EXAMPLES:
                replay = Path(folder) / f"{name}.html"
                export(replay, name, seed=42, compare=name in _DEMOS)
                # Fixed file times keep unchanged entries reproducible.
                archive.writestr(
                    ZipInfo(replay.name),
                    replay.read_bytes(),
                    compress_type=ZIP_DEFLATED,
                    compresslevel=9,
                )
        bundle.replace(target)
    print(f"Wrote {len(EXAMPLES)} replays to {target}")


if __name__ == "__main__":
    main()
