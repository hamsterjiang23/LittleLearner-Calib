"""CLI runner for the independent ACL Main audit pipeline (GRPO / Base-CoT / Chatty / External)."""

from __future__ import annotations

import argparse
from pathlib import Path

from littlelearner_calib.audit.engine import load_audit_config, run_audit


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--simulate", action="store_true", help="Offline mock test only")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--dtype", choices=["fp32", "bf16"], default=None)
    parser.add_argument("--device-map", default=None, help="Optional HF device_map (e.g. auto)")
    parser.add_argument("--local-files-only", action="store_true")
    parser.add_argument("--save-hidden-states", action="store_true")
    parser.add_argument("--no-hidden-states", action="store_true")
    parser.add_argument("--name", default=None)
    parser.add_argument("--split", choices=["smoke", "pilot", "main"], default=None)
    parser.add_argument("--questions", default=None)
    parser.add_argument("--no-free-verbal", action="store_true")
    parser.add_argument("--batch-size-greedy", type=int, default=None)
    parser.add_argument("--batch-size-sample", type=int, default=None)
    args = parser.parse_args()

    save_hs_ov = True if args.save_hidden_states else (False if args.no_hidden_states else None)
    cfg = load_audit_config(
        args.config,
        simulated=args.simulate,
        dtype_override=args.dtype,
        save_hidden_states_override=save_hs_ov,
        name_override=args.name,
        split_override=args.split,
        questions_override=args.questions,
        run_free_verbal_override=False if args.no_free_verbal else None,
        batch_size_greedy_override=args.batch_size_greedy,
        batch_size_sample_override=args.batch_size_sample,
    )
    counts = run_audit(
        cfg,
        device=args.device,
        local_files_only=args.local_files_only,
        device_map=args.device_map,
    )
    print(f"Done: {counts} -> {cfg.output}", flush=True)


if __name__ == "__main__":
    main()
