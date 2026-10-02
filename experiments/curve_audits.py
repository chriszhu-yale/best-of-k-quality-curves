"""Replay Envelope audits, retaining trajectories for the curve-reconstruction figures.

The displayed audit is the typical replication, whose maximum error is the lower
median over all replications. Exact reproduction of the saved stored summaries
verifies that the plotted trajectories use the original protocol.
"""
from pathlib import Path
import hashlib
import json
import numpy as np
from corpus_utils import seed_for, weighted_sums
from selection_weights import fast_weights

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/curve_audits"
OLD = ROOT / "results/audits"


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def replay(Y, A, record, budget, reps):
    name = record["case"]
    M, L = Y.shape
    ns = np.asarray(next(x for x in record["designs"] if x["n"] == budget)["quotas"]["envelope"])
    rng = np.random.default_rng(seed_for(f"audit_quota_{name}_{budget}"))
    finite = np.empty((reps, L))
    first_addresses = []
    for start in range(0, reps, 20):
        batch = min(20, reps - start)
        perm = np.argsort(rng.random((L, batch, M)), axis=2)
        if start == 0:
            first_addresses = [perm[r, 0, :ns[r]].tolist() for r in range(L)]
        sample = np.take_along_axis(np.broadcast_to(Y.T[:, None, :], perm.shape), perm, 2).cumsum(2)
        finite[start:start + batch] = (sample[np.arange(L), :, ns - 1].T / ns) @ A.T
    q = np.asarray(json.loads((OLD / f"designs_{L}.json").read_text())["q"]["envelope"])
    rng = np.random.default_rng(seed_for(f"audit_iid_{name}_{budget}"))
    ii = rng.integers(M, size=(reps, budget))
    u = rng.random((reps, budget))
    rr = np.minimum(np.searchsorted(q.cumsum(), u), L - 1)
    iid = .5 + (weighted_sums(rr, Y[ii, rr] - .5, L) / q) @ A.T / budget
    # Compute the first replication's estimates again directly from the sampled records.
    direct_mu = np.array([Y[ids, r].mean() for r, ids in enumerate(first_addresses)])
    assert np.max(abs(A @ direct_mu - finite[0])) < 1e-12
    direct_iid = .5 + ((Y[ii[0], rr[0]] - .5)[None, :] * A[:, rr[0]] / q[rr[0]]).mean(1)
    assert np.max(abs(direct_iid - iid[0])) < 1e-12
    assert sum(len(x) for x in first_addresses) == budget
    assert all(len(set(x)) == len(x) for x in first_addresses)
    return {"distinct": finite, "iid": iid}, {
        "distinct_first_pool_indices_by_rank": first_addresses,
        "iid_first_pool_indices": ii[0].tolist(),
        "iid_first_rank_indices": rr[0].tolist(),
        "indices_are_zero_based": True,
        "distinct_quotas": ns.tolist(),
    }


def main():
    plan_path = OUT / "figure_plan.json"
    plan = json.loads(plan_path.read_text())
    inputs = ROOT / "results/prepared/existing_arrays.npz"
    arrays = np.load(inputs)
    A = fast_weights(32)
    output = {}
    report = {"plan_sha256": sha(plan_path), "input_array_sha256": sha(inputs), "rows": []}
    for name in sorted(k for k in arrays.files if k.startswith("PPE_")):
        Y = arrays[name]
        record = json.loads((OLD / f"estimation_{name}.json").read_text())
        truth = A @ Y.mean(0)
        assert np.max(abs(truth - record["truth"])) < 1e-12
        budgets = [128, 512, 1024] if name in plan["main_reconstruction_cases"] else [512]
        for budget in budgets:
            estimates, addresses = replay(Y, A, record, budget, plan["replications"])
            for protocol, est in estimates.items():
                key = f"{name}__{protocol}__{budget}"
                output[key] = est
                err = np.max(abs(est - truth), axis=1)
                ref = next(x for x in record["rows"] if x["protocol"] == protocol and x["m"] == budget and x["method"] == "envelope")
                diagnostics = dict(mean_sup_error=float(err.mean()),
                    mean_sup_error_se=float(err.std(ddof=1) / np.sqrt(len(err))),
                    q95_sup_error=float(np.quantile(err, .95)),
                    curve_rmse=float(np.sqrt(np.mean((est - truth) ** 2))))
                diffs = {k: abs(v - ref[k]) for k, v in diagnostics.items()}
                assert max(diffs.values()) < 1e-12, (key, diffs)
                lo, hi = np.quantile(est, [.025, .975], axis=0)
                typical = int(np.argsort(err, kind="stable")[(len(err) - 1) // 2])
                row = dict(case=name, protocol=protocol, budget=budget, M=Y.shape[0], L=32,
                    total_records=int(Y.size), replications=len(est), selected_replication=0,
                    truth=truth.tolist(), first_estimate=est[0].tolist(),
                    typical_replication=typical, typical_estimate=est[typical].tolist(),
                    typical_sup_error=float(err[typical]),
                    pointwise_q025=lo.tolist(), pointwise_q975=hi.tolist(),
                    **diagnostics, reference_summary_max_abs_difference=max(diffs.values()),
                    first_sup_error=float(err[0]), first_error_percentile=float(np.mean(err <= err[0])))
                report["rows"].append(row)
            (OUT / f"addresses_{name}_{budget}.json").write_text(json.dumps(addresses, indent=2) + "\n")
            print(name, budget, "both protocols reproduced", flush=True)
    np.savez_compressed(OUT / "curve_audit_estimates.npz", **output)
    report.update(settings=15, protocol_budget_cases=len(report["rows"]),
        estimates_sha256=sha(OUT / "curve_audit_estimates.npz"),
        max_reference_summary_difference=max(r["reference_summary_max_abs_difference"] for r in report["rows"]))
    (OUT / "curve_audit_summary.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({k: report[k] for k in ["settings", "protocol_budget_cases", "max_reference_summary_difference"]}, indent=2))


if __name__ == "__main__":
    main()
