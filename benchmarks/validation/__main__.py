"""Run reproducible RoboPhysics checks without downloading data or installing software."""

import argparse
import json
import sys
from pathlib import Path

from . import GROUPS, run


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    selected = parser.add_mutually_exclusive_group()
    selected.add_argument("--groups", nargs="+", choices=GROUPS, default=["core"])
    selected.add_argument("--all", action="store_true", help="Require every optional group")
    parser.add_argument("--data-dir", type=Path, default=Path("build"))
    parser.add_argument("--quick", action="store_true", help="Shorten endurance and CUDA trials")
    parser.add_argument("--strict", action="store_true", help="Fail on diagnostic warnings too")
    parser.add_argument("--output", type=Path, help="Save JSON to this path instead of stdout")
    args = parser.parse_args(argv)
    groups = list(GROUPS) if args.all else args.groups
    if len(set(groups)) != len(groups):
        parser.error("Repeated group")
    result = run(groups, quick=args.quick, data_dir=args.data_dir, strict=args.strict, verbose=True)
    payload = json.dumps(result, allow_nan=False, indent=2)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(payload + "\n", encoding="utf-8")
    else:
        print(payload)
    print(result["counts"], file=sys.stderr)
    return 0 if result["accepted"] else 1


if __name__ == "__main__":
    sys.exit(main())
