"""Evaluate paired questions. HF inference is the default, simulation is always explicit."""

import argparse
from pathlib import Path

from littlelearner_calib.runner import run
from littlelearner_calib.study import load_study


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", type=Path, required=True)
    p.add_argument(
        "--simulate", action="store_true", help="Only for testing the pipeline, never science"
    )
    p.add_argument("--models-dir", type=Path, help="Parent of local folders named after model basenames")
    p.add_argument("--local-files-only", action="store_true", help="Use the Hugging Face cache offline")
    p.add_argument("--device", default="cuda")
    args = p.parse_args()
    study = load_study(args.config, simulated=args.simulate)
    count = run(
        study, device=args.device, local_files_only=args.local_files_only, models_dir=args.models_dir
    )
    print(f"Added {count} records. Expected {study.expected}. See {study.output}")


if __name__ == "__main__":
    main()
