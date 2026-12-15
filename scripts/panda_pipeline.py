# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = [
#   "numpy==1.26.4",
#   "mujoco==3.3.7",
#   "robosuite==1.5.2",
#   "numba==0.68.1",
#   "scipy==1.17.1",
#   "pillow==13.0.0",
#   "PyOpenGL==3.1.10",
# ]
# ///
"""Launch a matched Panda experiment from the three source checkouts."""

import os
import sys
from pathlib import Path


def main():
    root = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(root))
    for package in ("roboscenario", "robopolicy"):
        source = root.parent / package / "src"
        if not (source / package / "__init__.py").is_file():
            raise SystemExit(f"Missing {source}. See the Panda setup in README.md")
        sys.path.insert(0, str(source))

    if sys.argv[1:2] in (["run"], ["evaluate"], ["collect"]):
        os.environ.setdefault("MUJOCO_GL", "egl")
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    from robopolicy.panda_transfer import main as policy_main
    from roboscenario.panda_physics import main as data_main

    if sys.argv[1:2] == ["compare"]:
        from panda_reference import compare

        if len(sys.argv) != 3:
            raise SystemExit("Expected compare RUN_DIRECTORY")
        return compare(sys.argv[2])

    if sys.argv[1:2] in (["audit"], ["collect"]):
        return data_main(sys.argv[1:])
    return policy_main(sys.argv[1:])


if __name__ == "__main__":
    raise SystemExit(main())
