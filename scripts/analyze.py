"""Summarize a complete paired run, preserving simulation labels."""

import argparse
from pathlib import Path

from littlelearner_calib.runner import report
from littlelearner_calib.study import load_study


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", type=Path, required=True)
    p.add_argument("--simulate", action="store_true")
    args = p.parse_args()
    report(load_study(args.config, simulated=args.simulate))


if __name__ == "__main__":
    main()
