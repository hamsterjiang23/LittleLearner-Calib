"""Aggregate all completed real GPU audit runs into unified tables and scaling figures."""

from __future__ import annotations

from littlelearner_calib.audit.synthesize import (
    build_synthesis_markdown,
    load_run_summaries,
    plot_individuated_and_probes,
    plot_inverse_boundary_calibration,
    plot_posttraining_and_cot_verify,
    plot_remedies_and_merging,
    plot_scaling_summary,
)
from littlelearner_calib.study import ROOT


def main() -> None:
    audit_root = ROOT / "experiment_result/audit"
    runs = load_run_summaries(audit_root)
    out_dir = ROOT / "experiment_result/stages"
    md = build_synthesis_markdown(runs, out_dir / "synthesis_index.md")
    p1 = plot_inverse_boundary_calibration(runs, out_dir / "fig1_inverse_boundary_calibration.png")
    p2 = plot_individuated_and_probes(
        runs, out_dir / "fig2_individuated_and_probes.png", audit_root=audit_root
    )
    p3 = plot_scaling_summary(runs, out_dir / "fig_scaling_gen_vs_verify.png")
    p4 = plot_posttraining_and_cot_verify(
        runs, out_dir / "fig4_posttraining_and_cot_verify.png", audit_root=audit_root
    )
    p5 = plot_remedies_and_merging(out_dir / "fig5_remedies_and_merging.png", audit_root=audit_root)
    paper_fig = ROOT / "paper/fig"
    if paper_fig.parent.is_dir():
        plot_inverse_boundary_calibration(runs, paper_fig / "fig1_inverse_boundary.pdf", paper_mode=True)
        plot_individuated_and_probes(
            runs, paper_fig / "fig2_individuated_probes.pdf", audit_root=audit_root, paper_mode=True
        )
        plot_scaling_summary(runs, paper_fig / "fig3_gen_vs_verify.pdf", paper_mode=True)
        plot_posttraining_and_cot_verify(
            runs,
            paper_fig / "fig4_posttraining_cot.pdf",
            audit_root=audit_root,
            paper_mode=True,
        )
        plot_remedies_and_merging(
            paper_fig / "fig5_remedies.pdf", audit_root=audit_root, paper_mode=True
        )
    print(
        f"Synthesized {len(runs)} real runs -> {md} "
        f"(fig1={p1}, fig2={p2}, fig3={p3}, fig4={p4}, fig5={p5})",
        flush=True,
    )


if __name__ == "__main__":
    main()
