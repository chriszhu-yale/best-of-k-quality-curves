"""Rebuild the large-pool tables from saved paired audit results.

Every reported mean and Monte Carlo standard error is checked against the
stored replication arrays. This command requires no source corpus or new audit.
"""
from pathlib import Path
import json

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results/large_pool"
CONFIGURATIONS = [
    ("SAL_2048", "MATH500", "Llama 1B", r"$\mathrm{PRM}_D$"),
    ("SAL_3B_2048", "MATH500", "Llama 3B", r"$\mathrm{PRM}_D$"),
    ("RLH_MATH500_DS_ORM-Deepseek", "MATH500", "DeepSeek 7B", r"$\mathrm{ORM}_D$"),
    ("RLH_MATH500_DS_ORM-Mistral", "MATH500", "DeepSeek 7B", r"$\mathrm{ORM}_M$"),
    ("RLH_MATH500_Mistral_ORM-Mistral", "MATH500", "Mistral 7B", r"$\mathrm{ORM}_M$"),
    ("RLH_MATH500_Mistral_PRM-Mistral", "MATH500", "Mistral 7B", r"$\mathrm{PRM}_M$"),
    ("RLH_GSM8K_DS_ORM-Deepseek", "GSM8K", "DeepSeek 7B", r"$\mathrm{ORM}_D$"),
    ("RLH_GSM8K_DS_ORM-Mistral", "GSM8K", "DeepSeek 7B", r"$\mathrm{ORM}_M$"),
    ("RLH_GSM8K_Mistral_ORM-Mistral", "GSM8K", "Mistral 7B", r"$\mathrm{ORM}_M$"),
]


def verified_summaries():
    plan = json.loads((RESULTS / "experiment_plan.json").read_text())
    method_order = plan["point_methods"] + ["whole_pool"]
    summaries = {}
    checked = 0
    largest_difference = 0.0
    for identifier, (name, task, _, _) in enumerate(CONFIGURATIONS, 1):
        path = RESULTS / "point" / f"{name}.json"
        record = json.loads(path.read_text())
        assert record["name"] == name and record["domain"] == task
        assert record["reps"] == 1000
        with np.load(path.with_suffix(".npz")) as arrays:
            for row in record["rows"]:
                key = f"{row['protocol']}_error_n{row['n']}"
                values = arrays[key][method_order.index(row["method"])]
                assert values.shape == (1000,)
                summary = row["mean_sup_error"]
                difference = max(
                    abs(values.mean() - summary["mean"]),
                    abs(values.std(ddof=1) / np.sqrt(len(values)) - summary["se"]),
                )
                assert difference < 1e-14, (name, key, row["method"])
                largest_difference = max(largest_difference, float(difference))
                assert row["n"] % record["L"] == 0
                coordinate = (identifier, row["protocol"], row["n"] // record["L"], row["method"])
                assert coordinate not in summaries
                summaries[coordinate] = summary
                checked += 1
    assert checked == 513
    print(f"Verified {checked} saved means and standard errors; maximum difference {largest_difference:g}.")
    return summaries


def cell(summaries, identifier, protocol, multiple, method):
    value = summaries[(identifier, protocol, multiple, method)]
    return f"{1000 * value['mean']:.1f} ({1000 * value['se']:.1f})"


def table_row(values):
    return " & ".join(map(str, values)) + r" \\"


def main_table(summaries):
    methods = ["target_mixture", "harmonic", "generic_minimax", "gaussian_width", "envelope"]
    lines = [
        r"\begin{tabular}{rlllrrrrr}",
        r"\toprule",
        table_row(["ID", "Task", "Generator", "Judge", "Target-mixture", "Harmonic", "MMV", "GW", "Envelope"]),
        r"\midrule",
    ]
    for identifier, (_, task, generator, judge) in enumerate(CONFIGURATIONS, 1):
        values = [cell(summaries, identifier, "distinct", 2, method) for method in methods]
        lines.append(table_row([identifier, task, generator, judge, *values]))
    lines.extend([r"\bottomrule", r"\end{tabular}"])
    return "\n".join(lines) + "\n"


def detail_tables(summaries):
    blocks = []
    for protocol, budget_symbol, caption, label in [
        ("iid", "T", "Independent-query", "expanded_iid"),
        ("distinct", "n", "Distinct-label", "expanded_distinct"),
    ]:
        methods = ["uniform", "target_mixture", "harmonic", "generic_minimax", "gaussian_width", "envelope"]
        names = ["Uniform", "Target-mixture", "Harmonic", "MMV", "GW", "Envelope"]
        if protocol == "distinct":
            methods.append("whole_pool")
            names.append("Whole-pool")
        lines = [
            r"\begin{table}[H]",
            r"\centering\small\setlength{\tabcolsep}{3pt}",
            r"\begin{tabular}{" + "r" * (2 + len(methods)) + "}",
            r"\toprule",
            table_row(["ID", f"${budget_symbol}/L$", *names]),
            r"\midrule",
        ]
        for multiple in [2, 4, 8]:
            for identifier in range(1, len(CONFIGURATIONS) + 1):
                values = [cell(summaries, identifier, protocol, multiple, method) for method in methods]
                lines.append(table_row([identifier, multiple, *values]))
        lines.extend([
            r"\bottomrule",
            r"\end{tabular}",
            r"\caption{" + caption + r" full-curve errors ($\times10^3$), with Monte Carlo SEs from 1000 audits. IDs follow Table~\ref{tab:expanded_main}.}\label{tab:" + label + "}",
            r"\end{table}",
        ])
        blocks.append("\n".join(lines))
    return "\n\n".join(blocks) + "\n"


def main():
    summaries = verified_summaries()
    folder = ROOT / "tables"
    folder.mkdir(exist_ok=True)
    for name, content in [("large_pool_main.tex", main_table(summaries)),
                          ("large_pool_detail.tex", detail_tables(summaries))]:
        (folder / name).write_text(content)
        print(f"Wrote tables/{name}")


if __name__ == "__main__":
    main()
