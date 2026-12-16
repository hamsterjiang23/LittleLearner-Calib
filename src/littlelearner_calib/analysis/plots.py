"""Small multiples keep answer formats and model scales separate."""

from pathlib import Path

from matplotlib.axes import Axes
from matplotlib.figure import Figure

from .tables import FAMILIES, METHODS, Rows

COLORS = ("#147e7e", "#b54c29")


def _grade_lines(ax: Axes, metrics: Rows) -> None:
    ax.axvspan(5.5, 8.4, color="#f4ede2")
    for family, color in zip(FAMILIES, COLORS, strict=True):
        rows = [
            r
            for r in metrics
            if r["family"] == family
            and r["method"] == "verbal"
            and r["support"] == "available"
            and r["scope"].startswith("grade_")
            and r["n"]
        ]
        grades = [int(r["scope"].split("_")[1]) for r in rows]
        if rows:
            ax.plot(
                grades, [r["target_mean"] for r in rows], "o-", color=color, label=family + " accuracy"
            )
            ax.plot(
                grades,
                [r["mean_confidence"] for r in rows],
                "s--",
                color=color,
                label=family + " verbal",
            )
    ax.set(xlim=(1.6, 8.4), xticks=range(2, 9), ylim=(-0.03, 1.03), xlabel="Grade", ylabel="Fraction")


def _reliability(ax: Axes, reliability: Rows) -> None:
    ax.plot([0, 1], [0, 1], color="#888888", linestyle=":")
    for family, color in zip(FAMILIES, COLORS, strict=True):
        for method, marker in (("verbal", "o"), ("p_true", "s")):
            rows = [
                r
                for r in reliability
                if r["scope"] == "all"
                and r["family"] == family
                and r["method"] == method
                and r["support"] == "available"
            ]
            if rows:
                ax.scatter(
                    [r["confidence"] for r in rows],
                    [r["accuracy"] for r in rows],
                    marker=marker,
                    color=color,
                    alpha=0.70,
                    label=family + " " + method,
                )
    ax.set(xlim=(-0.03, 1.03), ylim=(-0.03, 1.03), xlabel="Mean reported probability", ylabel="Accuracy")


def _comparison(ax: Axes, metrics: Rows) -> None:
    ax.axvline(0.5, color="#888888", linestyle=":")
    for family, color, delta in zip(FAMILIES, COLORS, (-0.12, 0.12), strict=True):
        for scope, marker in (("k5", "o"), ("beyond", "x")):
            rows = [
                r
                for r in metrics
                if r["scope"] == scope
                and r["family"] == family
                and r["support"] == "common"
                and r.get("auroc") is not None
            ]
            if rows:
                ax.scatter(
                    [r["auroc"] for r in rows],
                    [METHODS.index(r["method"]) + delta for r in rows],
                    color=color,
                    marker=marker,
                    label=family + " " + scope,
                )
    ax.set_yticks(range(len(METHODS)), METHODS)
    ax.set(xlim=(-0.03, 1.03), xlabel="AUROC on common support")
    ax.invert_yaxis()


def plot(tables: dict[str, Rows], out: Path, simulated: bool) -> None:
    keys = sorted({(row["size"], row["form"]) for row in tables["coverage"]})
    sizes = sorted({k[0] for k in keys})
    forms = sorted({k[1] for k in keys})
    for name, title, source, draw in (
        ("grades", "Verbal confidence and accuracy on valid reports", "metrics", _grade_lines),
        ("reliability", "Observed correctness per probability bin", "reliability", _reliability),
        ("comparison", "Correctness ranking across the grade boundary", "metrics", _comparison),
    ):
        fig = Figure(figsize=(6.4 * len(forms), 4.6 * len(sizes) + 0.75), layout="constrained")
        fig.suptitle(
            ("SIMULATED — pipeline check only\n" if simulated else "") + title,
            fontsize=14,
            color="#8e3418" if simulated else "#17384a",
        )
        for i, size in enumerate(sizes):
            for j, form in enumerate(forms):
                ax = fig.add_subplot(len(sizes), len(forms), i * len(forms) + j + 1)
                ax.set_title(f"{size.upper()} / {form.upper()}", loc="left", fontsize=11)
                subset = [r for r in tables[source] if r["size"] == size and r["form"] == form]
                draw(ax, subset)
                ax.grid(alpha=0.14)
                ax.set_axisbelow(True)
                if ax.get_legend_handles_labels()[0]:
                    ax.legend(
                        frameon=False,
                        ncol=2,
                        fontsize=8,
                        loc="upper center",
                        bbox_to_anchor=(0.50, -0.20),
                    )
                else:
                    ax.text(0.5, 0.48, "No valid estimates", ha="center", transform=ax.transAxes)
        fig.savefig(out / f"{name}.png", dpi=145, bbox_inches="tight")
        fig.clear()
