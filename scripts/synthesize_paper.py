"""Aggregate all completed real GPU audit runs into unified tables and scaling figures."""

from __future__ import annotations

from littlelearner_calib.audit.synthesize import (
    build_synthesis_markdown,
    load_run_summaries,
    plot_scaling_summary,
)
from littlelearner_calib.study import ROOT


def main() -> None:
    audit_root = ROOT / "experiment_result/audit"
    runs = load_run_summaries(audit_root)
    out_dir = ROOT / "experiment_result/stages"
    md = build_synthesis_markdown(runs, out_dir / "synthesis_index.md")
    plotted = plot_scaling_summary(runs, out_dir / "fig_scaling_gen_vs_verify.png")
    print(f"Synthesized {len(runs)} real runs -> {md} (scaling_plot={plotted})", flush=True)


if __name__ == "__main__":
    main()
