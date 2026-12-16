"""Create paired MathCAMPS questions from cached or explicitly provided raw JSON."""

import argparse
import json
from pathlib import Path

from littlelearner_calib.data import prepare


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, help="Offline MathCAMPS JSON (pinned SHA-256)")
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    args = parser.parse_args()
    manifest = prepare(args.data_dir, args.input)
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
