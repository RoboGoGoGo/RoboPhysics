# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = [
#   "numpy==1.26.4",
#   "numba==0.68.1",
#   "scipy==1.17.1",
#   "pillow==13.0.0",
# ]
# ///
"""Launch a matched Panda experiment from source."""

import os
import sys
from pathlib import Path


def main():
    root = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(root))
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    if sys.argv[1:2] in (["audit"], ["collect"]):
        from robophysics.panda_trials import main as data_main

        return data_main(sys.argv[1:])

    if sys.argv[1:2] == ["compare"]:
        raise SystemExit(
            "External comparison moved to uv run --script scripts/panda_reference.py RUN_DIRECTORY"
        )

    source = root.parent / "robopolicy" / "src"
    if not (source / "robopolicy" / "__init__.py").is_file():
        raise SystemExit(f"Missing {source}. See the Panda setup in README.md")
    sys.path.insert(0, str(source))
    if sys.argv[1:2] == ["room"]:
        from scripts.panda_room import main as room_main

        return room_main(sys.argv[2:])

    from robopolicy.panda_transfer import main as policy_main

    return policy_main(sys.argv[1:])


if __name__ == "__main__":
    raise SystemExit(main())
