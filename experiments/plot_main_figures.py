"""Reproduce the main figures and allocation geometry from scientific summaries.

Run: python experiments/plot_main_figures.py
Add --include-iid to draw the companion independent-query reconstruction.
Raw benchmark downloads are not required for these plots.
"""
from pathlib import Path
import argparse
import csv
from math import comb, hypot, sqrt
import json

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.legend_handler import HandlerTuple
from matplotlib.ticker import PercentFormatter


ROOT = Path(__file__).resolve().parents[1]
FIGURES = ROOT / "figures"
INPUTS = ROOT / "results" / "figure_inputs"
BLUE, ORANGE, GRAY, PURPLE = "#0072B2", "#D55E00", "#737373", "#8856A7"
AUDIT_128_COLOR = "#D995AA"


def configure():
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 10,
        "axes.labelsize": 10, "axes.titlesize": 10.5,
        "legend.fontsize": 9.5, "xtick.labelsize": 9.5,
        "ytick.labelsize": 9.5, "axes.spines.top": False,
        "axes.spines.right": False, "axes.spines.left": True,
        "axes.linewidth": .6, "lines.linewidth": 1.7,
        "pdf.fonttype": 42,
    })


def save(fig, name):
    FIGURES.mkdir(parents=True, exist_ok=True)
    # Give the long vertical label in the reference figure a clear outer margin.
    padding = .16 if name == "reference_curves" else .1
    fig.savefig(FIGURES / f"{name}.pdf", bbox_inches="tight", pad_inches=padding,
                metadata={"CreationDate": None, "ModDate": None})
    fig.savefig(FIGURES / f"{name}.png", bbox_inches="tight", pad_inches=padding, dpi=220)
    plt.close(fig)


def reconstruction(protocol, color_128=AUDIT_128_COLOR):
    """Draw a typical saved audit and the pointwise ranges of all audits.

    The typical audit has the median maximum error (the lower median of
    the saved replications), so the drawn curve is representative.
    """
    configure()
    plan = json.loads((INPUTS / "curve_reconstruction.json").read_text())
    rows = plan["audits"]
    fig, axes = plt.subplots(1, 3, figsize=(6.45, 1.95), layout="constrained")
    k = np.arange(1, 33)
    used = []
    for ax, case, title in zip(axes, plan["main_reconstruction_cases"],
                               ["MATH / Skywork", "MATH / InternLM", "MBPP+ / Skywork"]):
        for budget, color, style in [(128, color_128, ":"), (1024, BLUE, "--")]:
            row = next(r for r in rows if (r["case"], r["protocol"], r["budget"])
                       == (case, protocol, budget))
            used.append(row)
            alpha = .20 if budget == 128 else .13
            ax.fill_between(k, row["pointwise_q025"], row["pointwise_q975"],
                            color=color, alpha=alpha, lw=0)
            ax.plot(k, row["typical_estimate"], color=color, ls=style, lw=1.35)
        ax.plot(k, row["truth"], color="#222222", lw=1.5)
        ax.set_xscale("log", base=2)
        ax.set_xticks([1, 4, 16, 32], [1, 4, 16, 32])
        ax.set_xlim(1, 32)
        ax.set_xlabel("Candidate budget $k$")
        ax.set_title(title, fontsize=9.5)
        ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
        ax.grid(axis="y", alpha=.18, lw=.5)
        ax.set_ylim(.20, .72)
        ax.set_yticks([.2, .4, .6])
    axes[0].set_ylabel("Correctness")
    noun = "labels" if protocol == "distinct" else "queries"
    handles = [Line2D([], [], color="#222222")]
    labels = ["All labels"]
    for budget, color, style in [(128, color_128, ":"), (1024, BLUE, "--")]:
        alpha = .20 if budget == 128 else .13
        handles.append((Patch(facecolor=color, alpha=alpha, lw=0),
                        Line2D([], [], color=color, ls=style, lw=1.35)))
        labels.append(f"{budget} {noun} (95% range)")
    fig.legend(handles, labels, handler_map={tuple: HandlerTuple(ndivide=1)},
               frameon=False, ncol=3, loc="outside lower center",
               fontsize=8.7, handlelength=1.9, columnspacing=1.2,
               handletextpad=.6)
    save(fig, "curve_reconstruction" if protocol == "distinct" else "independent_query_reconstruction")
    return used


METHODS = ["uniform", "target_mixture", "generic_minimax", "gaussian_width",
           "envelope", "full_calibration"]
NAMES = ["Uniform", "Target-mixture", "MMV", "GW", "Envelope", "Full-label reference"]
METHOD_COLORS = ["#85909E", "#9875AA", "#428F83", "#BA7C79", "#347FA5", "#737373"]
BUDGET_DOT_SIZE, BUDGET_MEAN_SIZE = 2.6**2, 22


def stack_points(x_points, mean_x_points, diameter=2.6, gap=.10):
    """Return deterministic vertical offsets in physical display points.

    Horizontal positions are fixed. Candidate placements use equally spaced
    lanes, and each horizontally overlapping component is centered on its row.
    The mean is used only to break placement ties; its diamond lies behind dots.
    """
    x = np.asarray(x_points, dtype=float)
    count = len(x)
    assert count and np.isfinite(x).all() and diameter > 0 and gap >= 0
    step = diameter + gap
    degree = np.array([sum(abs(x[i]-x[j]) < step for j in range(count) if j != i)
                       for i in range(count)])
    sorted_x = list(np.argsort(x, kind="stable"))
    seeds = [sorted_x, sorted_x[::-1],
             list(np.lexsort((np.arange(count), abs(x-mean_x_points), -degree)))]
    orders = [order[start:]+order[:start] for order in seeds for start in range(count)]
    components = []
    for index in sorted_x:
        if not components or x[index]-x[components[-1][-1]] >= step:
            components.append([index])
        else:
            components[-1].append(index)
    candidates = []
    for order in orders:
        placed = {}
        for i in order:
            available = []
            for lane in range(-count, count+1):
                y = lane*step
                if any(hypot(x[i]-x[j], y-z) < step-1e-9 for j, z in placed.items()):
                    continue
                available.append((abs(lane), abs(sum(placed.values())+y), lane, y))
            assert available
            placed[i] = min(available)[-1]
        offsets = np.array([placed[i] for i in range(count)])
        for component in components:
            offsets[component] -= (min(offsets[component])+max(offsets[component]))/2
        candidates.append(((max(abs(offsets)), sum(offsets*offsets), abs(sum(offsets))), offsets))
    return min(candidates, key=lambda item: item[0])[1]


def budget_comparisons():
    """Compare budget choices across nine configurations at two label budgets."""
    configure()
    rows = json.loads((INPUTS / "budget_selection_explicit.json").read_text())["rows"]
    fig, axes = plt.subplots(1, 2, figsize=(6.45, 2.10), sharey=True, layout="constrained")
    for panel, (ax, budget) in enumerate(zip(axes, [2, 8])):
        ax.set_xscale("log")
        ax.set_xlim(.015, 8)
        ax.set_xticks([.03, .1, .3, 1, 3], [".03", ".1", ".3", "1", "3"])
        ax.minorticks_off()
        ax.set_ylim(5.52, -.52)
        ax.grid(axis="x", color="#cccccc", alpha=.5, linewidth=.6)
        ax.axhline(4.5, color="#bbbbbb", linewidth=.6, ls=":")
        ax.set_xlabel("Test utility regret (percentage points)", fontsize=9)
        ax.set_title(f"({chr(97+panel)}) Label budget $n={budget}L$", fontsize=10, loc="left")
        ax.tick_params(axis="y", length=0, labelsize=9.5)
    axes[0].set_yticks(range(len(METHODS)), NAMES)
    for label in axes[0].get_yticklabels():
        label.set_fontweight("normal")
        label.set_color("#333333")
    # Freeze the axes before computing physical distances on the logarithmic axis.
    fig.canvas.draw()
    fig.set_layout_engine("none")
    used = []
    for ax, budget in zip(axes, [2, 8]):
        for i, method in enumerate(METHODS):
            source = "envelope" if method == "full_calibration" else method
            field = "full_label_regret" if method == "full_calibration" else "regret"
            records = sorted([r for r in rows if r["method"] == source
                              and r["n_over_L"] == budget and r["price"] == .1],
                             key=lambda r: r["id"])
            assert [r["id"] for r in records] == list(range(1, 10))
            values = np.array([r[field]["mean"] for r in records]) * 100
            mean = float(values.mean())
            x_points = ax.transData.transform(np.c_[values, np.full(9, i)])[:, 0]*72/fig.dpi
            mean_x_points = ax.transData.transform((mean, i))[0]*72/fig.dpi
            row_spacing = abs(ax.transData.transform((mean, i+1))[1]
                              - ax.transData.transform((mean, i))[1])*72/fig.dpi
            offsets = stack_points(x_points, mean_x_points)/row_spacing
            assert max(abs(offsets))+sqrt(BUDGET_DOT_SIZE)/2/row_spacing < .5
            color = METHOD_COLORS[i]
            ax.scatter(values, i+offsets, s=BUDGET_DOT_SIZE, color=color, alpha=.9,
                       zorder=3, marker="o", linewidths=0)
            ax.scatter(mean, i, marker="D", s=BUDGET_MEAN_SIZE, facecolor="white",
                       edgecolor=color, linewidth=.95, zorder=2)
            # A transparent outline identifies the mean without masking any dot.
            ax.scatter(mean, i, marker="D", s=BUDGET_MEAN_SIZE, facecolor="none",
                       edgecolor=color, linewidth=.95, zorder=4)
            used.append({"method": method, "budget_over_L": budget,
                         "configuration_ids": [r["id"] for r in records],
                         "regret_percentage_points": values.tolist(),
                         "mean_percentage_points": mean,
                         "vertical_offsets": offsets.tolist(),
                         "row_spacing_points": row_spacing})
    save(fig, "budget_selection")
    return used


def reference_curves():
    """Show observed quality curves and exact finite-pool selection probabilities."""
    configure()
    fig, axes = plt.subplots(1, 3, figsize=(6.45, 2.05), layout='constrained')
    ranks = np.arange(1, 33)
    curves = []

    with (INPUTS / "reference_curves.csv").open(newline="") as file:
        records = list(csv.DictReader(file))

    def curve(task, judge):
        selected = sorted((r for r in records if r["task"] == task and r["judge"] == judge),
                          key=lambda r: int(r["candidate_budget"]))
        assert [int(r["candidate_budget"]) for r in selected] == list(range(1, 33))
        values = [float(r["quality"]) for r in selected]
        curves.append({"task": task, "judge": judge, "quality": values})
        return values

    judges = [
        ('Skywork-Reward-Llama-3.1-8B', 'Skywork', BLUE, '-'),
        ('ArmoRM-Llama3-8B-v0.1', 'ArmoRM', ORANGE, '--'),
        ('internlm2-1_8b-reward', 'InternLM', PURPLE, '-.'),
    ]
    for judge, name, color, style in judges:
        axes[0].plot(ranks, curve('math', judge), color=color, ls=style, label=name)
    for task, name, color, style in [
        ('math', 'MATH', BLUE, '-'), ('mbpp_plus', 'MBPP+', ORANGE, '--')
    ]:
        axes[1].plot(ranks, curve(task, judges[0][0]), color=color, ls=style, label=name)
    for i, ax in enumerate(axes[:2]):
        ax.set_xscale('log', base=2)
        ax.set_xticks([1, 4, 16, 32], [1, 4, 16, 32])
        ax.set_xlim(1, 32)
        ax.set_ylim(.315, .595)
        ax.set_yticks([.35, .45, .55])
        ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
        ax.grid(axis='y', lw=.5, alpha=.18)
        ax.set_xlabel('Candidate budget $k$', fontsize=9.5)
        ax.legend(frameon=False, loc='lower right' if i else 'upper left',
                  fontsize=8.5, handlelength=2.6, labelspacing=.15, borderaxespad=.3)
    axes[0].set_ylabel('Selected-answer correctness', fontsize=9.5)
    axes[0].set_title('(a) MATH: different judges', fontsize=9.5, loc='left')
    axes[1].set_title('(b) Skywork: different tasks', fontsize=9.5, loc='left')

    probabilities = {}
    for budget, color, style in [
        (1, '#555555', ':'), (2, BLUE, '-'),
        (4, ORANGE, '--'), (8, PURPLE, '-.'),
    ]:
        values = [comb(int(r)-1, budget-1)/comb(32, budget)
                  if r >= budget else 0. for r in ranks]
        probabilities[str(budget)] = values
        axes[2].plot(ranks, values, color=color, ls=style, label=f'$k={budget}$')
    axes[2].set_xlim(1, 32)
    axes[2].set_ylim(0, .275)
    axes[2].set_xticks([1, 8, 16, 24, 32])
    axes[2].set_yticks([0, .1, .2])
    axes[2].yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    axes[2].set_xlabel('Judge rank $r$', fontsize=9.5)
    axes[2].set_ylabel('Selection probability', fontsize=9.5)
    axes[2].set_title('(c) Selection across ranks', fontsize=9.5, loc='left')
    axes[2].legend(frameon=False, loc='upper left', fontsize=8.5,
                   handlelength=2.6, labelspacing=.15)
    axes[2].grid(axis='y', alpha=.18, lw=.5)
    save(fig, "reference_curves")
    return {"reference_curves": curves, "rank_probabilities": probabilities}


def allocation_geometry():
    """Compare four rank allocations and their maximum importance weights."""
    L = 32
    ranks = np.arange(1, L + 1)
    A = np.array([[comb(r-1, k-1)/comb(L, k) if r >= k else 0.
                   for r in range(1, L+1)] for k in range(1, L+1)])
    b = A.max(axis=0)
    grid = np.array([1, 2, 4, 8, 16, 32])
    saved = json.loads((ROOT / "results/audits/designs_32.json").read_text())
    proposals = {
        "Envelope": b/b.sum(),
        "Harmonic": 1/(L-ranks+1)/sum(1/ranks),
        "Grid-mixture": A[grid-1].mean(axis=0),
        "MMV": np.asarray(saved["q"]["generic_minimax"]),
    }
    for label, key in [("Envelope", "envelope"), ("Harmonic", "harmonic"),
                       ("MMV", "generic_minimax")]:
        assert np.max(np.abs(proposals[label] - np.asarray(saved["q"][key]))) < 1e-14
    for proposal in proposals.values():
        assert np.min(proposal) > 0 and abs(proposal.sum()-1) < 1e-12
    styles = [
        ("Envelope", BLUE, "-", "o"),
        ("Harmonic", ORANGE, "--", "s"),
        ("Grid-mixture", PURPLE, "-.", "^"),
        ("MMV", "#555555", ":", "D"),
    ]
    with plt.rc_context({
        "font.family": "DejaVu Sans", "font.size": 9,
        "axes.labelsize": 9, "axes.titlesize": 9.5,
        "xtick.labelsize": 8.5, "ytick.labelsize": 8.5,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.linewidth": .6, "pdf.fonttype": 42,
    }):
        fig, axes = plt.subplots(1, 2, figsize=(6.45, 2.15), layout="constrained")
        for name, color, linestyle, marker in styles:
            for ax, values in [(axes[0], proposals[name]), (axes[1], b/proposals[name])]:
                ax.plot(ranks, values, label=name, color=color, ls=linestyle,
                        lw=1.4, marker=marker, ms=2.8,
                        markevery=[0, 7, 15, 23, 27, 29, 31], markeredgewidth=.4)
        axes[0].set(yscale="log", ylim=(.004, .65), ylabel="Query probability $q_r$")
        axes[0].set_yticks([.005, .01, .05, .1, .5], ["0.5%", "1%", "5%", "10%", "50%"])
        axes[0].minorticks_off()
        axes[1].set(ylim=(0, 6.4), ylabel="Importance ratio $b_r/q_r$")
        axes[1].set_yticks([0, 2, 4, 6])
        for ax, title in zip(axes, ["(a) Rank allocations", "(b) Importance ratios"]):
            ax.set_title(title, loc="left", pad=5)
            ax.set_xlim(1, 32)
            ax.set_xticks([1, 8, 16, 24, 32])
            ax.set_xlabel("Judge rank $r$")
            ax.grid(axis="y", alpha=.18, lw=.5)
        fig.legend(*axes[0].get_legend_handles_labels(), loc="outside lower center",
                   ncol=4, frameon=False, fontsize=9, handlelength=2.0, columnspacing=1.5)
        save(fig, "allocation_geometry")
    return {name: {"D": float(np.max(b/q)),
                   "V": float(np.max((A*A/q).sum(axis=1))),
                   "top_probability": float(q[-1]),
                   "bottom_probability": float(q[0]),
                   "q": q.tolist()}
            for name, q in proposals.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--include-iid", action="store_true",
                        help="also draw the independent-query reconstruction")
    args = parser.parse_args()
    reference_curves()
    reconstruction("distinct")
    budget_comparisons()
    allocation_geometry()
    if args.include_iid:
        reconstruction("iid")
    print("Saved reference_curves, curve_reconstruction, budget_selection, and allocation_geometry in figures/.")


if __name__ == "__main__":
    main()
