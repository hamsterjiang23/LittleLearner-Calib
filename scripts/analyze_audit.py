"""Generate Exp 1-5 statistical tables, figures, and Markdown report for an audit run."""

from __future__ import annotations

import argparse
from pathlib import Path

from littlelearner_calib.audit.engine import load_audit_config
from littlelearner_calib.audit.report import generate_audit_report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=None)
    parser.add_argument("--run-dir", type=Path, default=None)
    parser.add_argument("--simulate", action="store_true")
    parser.add_argument("--dtype", choices=["fp32", "bf16"], default=None)
    parser.add_argument("--bootstrap", type=int, default=None)
    parser.add_argument("--permutations", type=int, default=1000)
    args = parser.parse_args()

    if args.run_dir is not None:
        run_dir = args.run_dir
        n_boot = (
            args.bootstrap
            if args.bootstrap is not None
            else (2000 if run_dir.name.startswith("audit-grpo-main512-") else 1000)
        )
        seed = 42
    elif args.config is not None:
        cfg = load_audit_config(args.config, simulated=args.simulate, dtype_override=args.dtype)
        run_dir = cfg.output
        n_boot = args.bootstrap if args.bootstrap is not None else cfg.bootstrap
        seed = cfg.seed
    else:
        raise SystemExit("Provide either --run-dir or --config")

    report_path = generate_audit_report(run_dir, n_boot=n_boot, n_perm=args.permutations, seed=seed)
    print(report_path, flush=True)


if __name__ == "__main__":
    main()
