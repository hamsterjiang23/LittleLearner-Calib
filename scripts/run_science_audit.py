"""CLI runner for Experiment 6A: Grade-stratified non-math ScienceQA audit."""

from __future__ import annotations

import argparse
from pathlib import Path

from littlelearner_calib.audit.science_qa import prepare_scienceqa, run_science_audit
from littlelearner_calib.study import ROOT


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=None)
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--simulate", action="store_true")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--dtype", choices=["fp32", "bf16"], default=None)
    parser.add_argument("--device-map", default=None)
    parser.add_argument("--local-files-only", action="store_true")
    parser.add_argument("--no-hidden-states", action="store_true")
    args = parser.parse_args()

    if args.prepare_only:
        manifest = prepare_scienceqa(ROOT / "data")
        print(manifest, flush=True)
        return
    if args.config is None:
        raise SystemExit("Provide --config or --prepare-only")
    out = run_science_audit(
        args.config,
        simulated=args.simulate,
        device=args.device,
        dtype_override=args.dtype,
        local_files_only=args.local_files_only,
        save_hidden_states=not args.no_hidden_states,
        device_map=args.device_map,
    )
    print(f"ScienceQA audit complete -> {out / 'report/report.md'}", flush=True)


if __name__ == "__main__":
    main()
