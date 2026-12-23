"""
Compare two saved regression runs, as regression.py does after a replay.

    uv run python scripts/compare_runs.py <baseline>.json <run>.json [--brief]

--brief prints only the group totals and the number of changed passages. Useful when the tags of
two runs differ (renamed options, a run measured with another script version).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from regression import compare, load


def main() -> None:
    """Print the comparison."""
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("baseline", type=Path)
    parser.add_argument("run", type=Path)
    parser.add_argument("--brief", action="store_true")
    args = parser.parse_args()
    lines = compare(load(args.run), load(args.baseline))
    if args.brief:
        changed = sum(1 for line in lines if line.startswith("  20") and "WRONG" not in line)
        lines = [line for line in lines if line.startswith(("recent", "older"))]
        lines.append(f"changed passages: {changed}")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
