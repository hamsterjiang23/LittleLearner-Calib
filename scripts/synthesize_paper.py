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
    plot_v3_app_dualgate_sqa,
    plot_v3_app_gen_verify,
    plot_v3_app_probes,
    plot_v3_fig1_boundary_flip,
    plot_v3_fig3_indiv_verify,
    plot_v3_fig4_transfer_merge,
    plot_v4_fig5_lightweight_stage9,
    plot_v5_fig_overview,
    plot_v6_app_anatomy,
    plot_v6_fig8_mitigation_modes,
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
        # Print-native 1:1 (6.30 in) v6.0 VERPO/GLES red-orange-blue figures (all 10)
        plot_v3_fig1_boundary_flip(runs, paper_fig / "fig1_rq1_boundary_flip.pdf", audit_root=audit_root)
        # Keep the manually typeset overview when refreshing data-driven plots.
        overview = paper_fig / "fig_overview.pdf"
        if not overview.exists():
            plot_v5_fig_overview(overview)
        plot_v3_app_gen_verify(runs, paper_fig / "fig_app_gen_verify.pdf")
        plot_v3_fig3_indiv_verify(runs, paper_fig / "fig3_rq2_indiv_verify.pdf", audit_root=audit_root)
        plot_v3_app_probes(paper_fig / "fig_app_probes.pdf", audit_root=audit_root)
        plot_v3_fig4_transfer_merge(paper_fig / "fig4_rq34_transfer_merge.pdf", audit_root=audit_root)
        plot_v4_fig5_lightweight_stage9(paper_fig / "fig5_lightweight_stage9.pdf", audit_root=audit_root)
        plot_v6_fig8_mitigation_modes(paper_fig / "fig_stage9_mitigations.pdf", audit_root=audit_root)
        plot_v3_app_dualgate_sqa(runs, paper_fig / "fig_app_dualgate_sqa.pdf", audit_root=audit_root)
        plot_v6_app_anatomy(paper_fig / "fig_stage9_anatomy.pdf", audit_root=audit_root)
    print(
        f"Synthesized {len(runs)} real runs -> {md} "
        f"(fig1={p1}, fig2={p2}, fig3={p3}, fig4={p4}, fig5={p5})",
        flush=True,
    )


if __name__ == "__main__":
    main()
