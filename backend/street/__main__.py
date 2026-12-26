"""Run the street checks without starting geometry prediction or training."""
import argparse
import json
from pathlib import Path

from .gate import check_street


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("--min-sources", type=int, default=2)
    parser.add_argument("--fps", type=float, help="Uniform extracted frames per second, estimated timing only")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    try:
        report = check_street(**vars(args))
    except (ValueError, OSError, KeyError, TypeError) as exc:
        parser.error(str(exc))
    print(json.dumps(report, indent=2, allow_nan=False))
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
