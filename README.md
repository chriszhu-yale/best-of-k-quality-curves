# Auditing Best-of-k Selection

Research code accompanying *Auditing Best-of-k Selection: Minimax Label Complexity of Quality Curves* by Chris Zhu (Yale University).

The code estimates the complete quality curve from a shared set of outcome labels. It includes Envelope, Uniform, Target-mixture, Grid-mixture, Harmonic, Dyadic, two power allocations, minimax-variance (MMV), Gaussian-width (GW), and Whole-pool comparisons under their stated sampling protocols. Numerical records include every evaluated setting and method, including sensitivity comparisons.

## Start here

Use Python 3.11 or 3.12 in an isolated environment:

```sh
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python reproduce.py quick
python reproduce.py figures
```

The quick check verifies selection coefficients, the linear-memory Envelope construction, the Grid-mixture ratio, quota budgets and caps, unbiasedness in small exact examples, and budget-selection tie handling. Figure reconstruction reads small scientific summaries in `results/figure_inputs/`; it needs no source corpus. The three main figures and the allocation-geometry comparison are written to `figures/`. Add `--include-iid` to `python experiments/plot_main_figures.py` to draw the supplementary reconstruction panel.

Run `python reproduce.py tables` to rebuild the main and supplementary large-pool comparison tables in `tables/`, including Target-mixture and Harmonic; this verifies the saved means and standard errors against their paired replication arrays and requires no source corpus.

Run `python reproduce.py budget-tables` to reconstruct all 720 held-out budget comparisons, the complete comparison and paired-difference tables, and the Figure 3 input from the saved decisions and test curves. All eight allocations and five prices are retained. Figure 3 displays Uniform, Target-mixture, MMV, GW, Envelope, and the full-label reference at the primary price. The complete tables retain Harmonic, Grid-mixture, and Whole-pool as well. Methods have equal typographic emphasis. Figure 3 uses method colors and compact vertical stacking to separate nearby configuration results; vertical offsets carry no quantitative meaning.

The full source-label reconstruction uses Python 3.11 or 3.12 because the pinned upstream ANTLR dependency uses an API removed in Python 3.13. The numerical replay and figure checks also ran on Python 3.13.

`configs/validated_environment.json` records the exact NumPy, SciPy, Matplotlib, scikit-learn, PyArrow, and threadpoolctl versions used for the release checks. `requirements-numerics-lock.txt` pins that tested numerical stack. The version ranges in `requirements.txt` are installation guidance. They do not imply that every supported package combination has been tested.

## Reproduction levels

1. **Inspect the results and reconstruct figures.** The repository retains full numerical comparisons, paired replication errors where available, numerical design probabilities, and the displayed figure inputs. This level requires no model inference or dataset download.
2. **Replay the audit experiments.** Acquire the public sources and build rank-sorted arrays using the commands below. Fixed seeds and cached label-independent numerical designs reproduce the paper's audit protocols.
3. **Rebuild source labels.** The SAL preparation stages run the pinned Qwen mathematics checker on public completions. This is the slowest step. Released RLHFlow outcome labels are used for its primary experiments. Generating new model completions or reward scores is outside these cached-corpus experiments.

Release validation ran the exact small checks and replayed four representative real-data settings with 1,000 replications each: all eight independent-query allocations and three fixed-quota allocations. These reproduced their stored paired errors to floating-point tolerance. The main figures were also checked against the manuscript figures. The small-pool pipeline was additionally run from six fresh official PPE/G-Eval downloads, with byte-hash checks and reconstruction of all 19 settings. SAL source-label reconstruction is a separate reproduction stage. The recorded results come from the completed study; see `artifacts/representative_replay.json` for the precise replay scope.

## Public data preparation

`configs/data_sources.json` contains official URLs, fixed source revisions, expected byte sizes, and SHA-256 hashes. Downloads fail if the source bytes differ. See [DATA.md](DATA.md) for source attribution and data terms. The repository does not redistribute source articles, prompts, completions, or candidate-level outcome arrays.

Run these stages in order for the complete primary corpus collection:

```sh
python reproduce.py prepare-small
python reproduce.py prepare-wmt
python reproduce.py prepare-sal --workers 4
python reproduce.py prepare-large --workers 4
```

- `prepare-small`: PPE and the four SummEval dimensions; creates 19 settings initially.
- `prepare-wmt`: both WMT22 language pairs and both GPT-4 scoring variants.
- `prepare-sal`: SAL 1B at pool sizes 256, 1024, and 2048; adds SAL 256 to the shared small-pool cache. The pinned parser and grader use the documented three-second timeout and expression guard.
- `prepare-large`: SAL 3B and the seven released RLHFlow generator/judge configurations; creates the large-pool manifest.

The large raw corpora require several GB of disk space. To check an existing download without downloading it again, use `python experiments/acquire_data.py all --verify-only`. The preparation steps preserve the source-defined candidate pools and judge orderings. Ties use fixed label-independent rules. WMT quality uses the specified clipped MQM transformation; SummEval uses the released human ratings. No parameter is chosen from the audit errors.

## Where each part of the paper is computed

Section, table, and figure numbers are those of the paper. An entry in the third column is a stage of `reproduce.py`, run as `python reproduce.py <stage>`, unless a script is named. The sections below give the protocols.

| Paper | Content | Stage or script | Output |
|---|---|---|---|
| Sections 3.1 and 4.1 | Selection probabilities, linear-time Envelope, shared estimator, quotas | `quick` | `artifacts/quickcheck.json` |
| Section 3.4, Appendix A.3 | Checks of the lower-bound construction | `theory` | `results/theory/` |
| Section 4.1, Table 30 | Guaranteed error for 1,000 pools of 256 responses | `worked-example` | `results/label_cost/worked_example.json` |
| Figure 1 | Reference curves and selection probabilities | `figures` | `figures/reference_curves.pdf` |
| Table 2, Tables 7 to 14 | Allocations on all 26 settings, both protocols, all label budgets | `audit`, `allocation`, `pool` | `results/audits/`, `results/allocation/`, `results/pool_comparison/` |
| Figure 2, Appendix F.2 | Curves estimated by single audits | `experiments/curve_audits.py`, then `figures` | `results/curve_audits/`, `figures/curve_reconstruction.pdf` |
| Table 3, Tables 19 and 20 | Large-pool audits | `tables` | `tables/large_pool_main.tex`, `tables/large_pool_detail.tex` |
| Figure 3, Tables 21 to 25 | Budget selection for new inputs | `budget-tables`, `figures` | `tables/budget_comparisons.tex`, `figures/budget_selection.pdf`, `results/large_pool/` |
| Section 5.2 | Reference-curve values for Llama 1B on MATH500 | `sal-curve` | `results/sal_curve/sal_curve_values.json` |
| Figure 4, Table 4 | Allocation shapes | `figures`, `audit`, `allocation` | `figures/allocation_geometry.pdf`, `results/audits/`, `results/allocation/` |
| Table 5 | Resolution of the candidate-budget grid | `experiments/budget_losses.py` | `results/pilot_prediction/decisions.json` |
| Table 6 | Solve times of the MMV and GW designs | `audit` | `results/audits/designs_*.json` |
| Tables 15 and 16 | Sensitivity to score ties | `experiments/pool_comparison.py --tie-task 0` (indices 0 to 8) | `results/pool_comparison/` |
| Table 17 | Whole-pool audits and per-input costs | `cost` | `results/input_cost/` |
| Figure 5 | Reference curves of the 15 PPE settings | data only | `results/curve_audits/reference_curves.csv` |
| Figures 6 and 7 | Scaling on simulated outcomes and on nested real pools | `experiments/selection_weights.py`, `scaling` | `results/reference_checks/`, `results/pool_scaling/` |
| Table 18 | Prediction-assisted estimation | `prediction` | `results/prediction/` |
| Appendix J.1 | Checks of the variance-dependent lower bound | `instance-bound` | `results/instance_bound/instance_lower_bound.json` |
| Table 26 | `V*(sigma^2)/V*(1/4)` for each corpus | `variance-ratio` | `results/instance_bound/variance_ratio.json` |
| Tables 27 and 28 | Predictions and allocations fitted on a pilot sample | `experiments/pilot_prediction.py` | `results/pilot_prediction/`, `artifacts/additional_experiments.md` |
| Table 31 | Label cost relative to generation and scoring | `label-cost` | `results/label_cost/cost_accounting.json` |
| Table 32 | Small pools at label budgets `2L`, `4L`, `8L` | `small-budgets` | `results/small_pool_budgets/` |
| Table 33 | Evaluating a judge on a task from an audit | `judges` | `results/judge_evaluation/` |

## Full-curve accuracy (Section 5.1; Appendices C to F)

```sh
python reproduce.py audit --kind existing
python reproduce.py audit --kind wmt
python reproduce.py audit --kind 1024
python reproduce.py audit --kind 2048
python reproduce.py allocation
python reproduce.py pool
```

`audit_benchmarks.py` runs the shared-estimator comparisons across label budgets, including finite-corpus MMV optimization and both Envelope quota rules. `allocation_comparison.py` runs Grid-mixture and the other allocations at the common primary budgets, using paired pool indices and uniforms; it also replays the three fixed-quota allocations. `pool_comparison.py` evaluates the complete-pool baseline with the same distinct-label budget, including the partial final pool when needed.

Both numerical designs are label-independent in these primary comparisons. MMV minimizes a worst-coordinate second-moment objective; GW uses a Monte Carlo Gaussian-width objective. Their cached probabilities and solver diagnostics are in `results/audits/designs_*.json`. To solve a design again, move the corresponding file out of both `results/audits/` and `results/prepared/`, then run `python experiments/audit_benchmarks.py --design 32` (change the pool size as needed). Re-solving a floating-point optimizer on another platform can change its final iterate slightly.

To replay the stored paired errors for a selected prepared case:

```sh
python experiments/check_cached_results.py --case SummEval_coherence --finite
```

Omit `--case` to check all 26 settings. This uses the full 1,000-replication protocol and can take appreciable time for the largest pools.

Figure 2 draws, for each of its three cases and each label budget, the audit whose maximum error is the lower median of the 1,000 saved audits; the shaded ranges use all 1,000. `python experiments/curve_audits.py` replays these audits, checks them against the stored summaries, and writes `results/curve_audits/curve_audit_summary.json`, where the `typical_*` fields hold the plotted audit and the `first_*` fields hold the first replication. The plan in `results/curve_audits/figure_plan.json` was written before the audits were replayed and fixed the first replication for display; the figure now shows the median audit, and both audits are stored.

## Budget selection for new inputs (Section 5.2; Appendix I)

For the 63 initial SAL/PPE settings:

```sh
python reproduce.py budget-prepare
python reproduce.py budget-run --index 0
```

`budget-prepare` writes the manifest `results/budget_selection/manifest.json`, which identifies every index. Run indices 0 through 62 for the full initial collection. For the nine large-pool settings, including the shared SAL 1B reference:

```sh
python reproduce.py large-prepare
python reproduce.py large-point --index 0
python reproduce.py large-budget --index 0
```

Run indices 0 through 8. There are 100 input splits and 20 audits per split. Audit decisions are formed from the audit set before the test outcomes are used. The generation cost is linear in candidate count, c(k) = rho * (k - 1) / (L - 1), with rho in {0, 0.025, 0.05, 0.1, 0.2}. These are five price weights for the same cost shape. The numerical outputs retain all prices, budgets, methods, and split-level decisions. The separate input-cost experiment charges for acquiring labels and opening inputs. The combined 71-setting CSV is retained in `results/large_pool/combined_71_primary_heldout_settings.csv`; the SAL 1B reference is counted once.

These stages reuse an existing complete result if it is present. Move that setting's `.json` and `.npz` files from `results/large_pool/point/` or `heldout/` before requesting a fresh rerun. Source data and cached label-independent designs can remain in place.

The paired Harmonic and Grid-mixture extension uses the same nine configurations, 100 splits, 20 audits, two label budgets, and five prices. Envelope is replayed as a control: its selected budgets must agree with every stored decision. After preparing the arrays above, run:

```sh
python reproduce.py budget-explicit --index 0
```

Repeat indices 0 through 8. Distributed results are reused when present; to write a fresh run while retaining them, use `python experiments/budget_explicit_allocations.py --index 0 --output artifacts/budget_rerun`, then repeat the remaining indices and run `python experiments/summarize_budget_explicit.py --results artifacts/budget_rerun`. The extension's plan, source hashes, raw choices, and all-price summaries are in `results/budget_explicit_allocations/`. Standard errors and paired differences are computed across split means after averaging the 20 audits within each split. The original six-method records remain in `results/large_pool/heldout/`.

The complete extension was run for all nine settings. A separate check recalculated all 720 summary rows directly from the selected budgets and test curves, and the packaged runner was replayed on the 100 splits of the DeepSeek MATH500/DeepSeek ORM setting.

`python reproduce.py sal-curve` writes the reference-curve values quoted in Section 5.2 for Llama 1B on MATH500 (`L = 2048`): the peak of the curve, its value at the mean selected budget, and the share of pools that contain a correct response.

## Lower-bound checks, scaling, prediction, ties, and input cost (Appendices A, B, E, G, and H)

| Paper | Experiment | Entry point | Results |
|---|---|---|---|
| Table 18 | Score predictions and corrected isotonic estimates | `python reproduce.py prediction` | `results/prediction/` |
| Figure 7 | Fixed query budget across nested candidate pools | `python reproduce.py scaling` | `results/pool_scaling/` |
| Table 17 | Per-input plus per-label cost | `python reproduce.py cost` | `results/input_cost/` |
| Appendix A.3 | Original base-16 balanced-sign diagnostic | `python reproduce.py lower-simulation` | `results/theory/` |
| Appendices A.3 and B | Current sequential lower bound, retained diagnostics, and general-quota checks | `python reproduce.py theory` | `results/theory/sequential/`, `results/theory/`, `results/allocation/` |
| Figure 6 | Fresh Bernoulli full-curve scaling | `python experiments/selection_weights.py` | `results/reference_checks/` |
| Tables 15 and 16 | Fixed tie-order sensitivity | `python experiments/pool_comparison.py --tie-task 0` (indices 0–8) | `results/pool_comparison/` |

The `theory` command first checks the current base-8 sequential-decoding construction in Appendix A.3 using `experiments/sequential_lower_bound.py`. It verifies exact rational constants, combinatorial mixture identities, recovery of all signs, and the information inequalities. Results are written to `results/theory/sequential/`. These checks supplement the analytic proof.

The remaining lower-bound checks and `lower-simulation` retain the original base-16 construction and its numerical records. They concern independent threshold decoding, and do not test the current sequential decoder. The `theory` command also checks the allocation and general-quota identities.

The prediction comparison uses all 34 primary score/label settings. The cost experiment matches the expected total cost using a label-independent mixture of adjacent integer budgets and retains all tested input costs. The nested-pool experiment selects candidates independently of their scores and labels, then restores each subset's fixed judge ordering.

## Instance-dependent bound, label cost, small pools, and judges (Section 4.1; Appendices J to M)

`python reproduce.py analyses` runs every script in the table below; each row can also be run alone. `instance-bound` and `label-cost` use no data. The others read the prepared outcome arrays in `results/prepared/` (`existing_arrays.npz`, `wmt_arrays.npz`, `sal_1024_arrays.npz`, `sal_2048_arrays.npz`) built by the preparation stages above, through the loader in `experiments/datasets.py`.

| Paper | Script | Command | Output |
|---|---|---|---|
| Appendix J: checks of the variance-dependent lower bound; `V*(1)/B_L` and the largest admissible error for each pool size | `experiments/instance_lower_bound.py` | `python reproduce.py instance-bound` | `results/instance_bound/instance_lower_bound.json` |
| Table 26: `V*(sigma^2)/V*(1/4)` for each corpus | `experiments/variance_ratio.py` | `python reproduce.py variance-ratio` | `results/instance_bound/variance_ratio.json` |
| Section 4.1 and Table 30: guaranteed radii, quotas, and separate-audit comparison for 1,000 pools of 256 responses | `experiments/worked_example.py` | `python reproduce.py worked-example` | `results/label_cost/worked_example.json` |
| Table 31: labeled share, inputs with a label, and cost ratios under Envelope quotas | `experiments/cost_accounting.py` | `python reproduce.py label-cost` | `results/label_cost/cost_accounting.json` |
| Table 32: distinct-label audits of the small pools at `n = 2L, 4L, 8L` | `experiments/small_pool_budgets.py` | `python reproduce.py small-budgets` | `results/small_pool_budgets/small_pool_budgets.json`, `results/small_pool_budgets/small_pool_budgets_table.tex` |
| Table 33 and Appendix M: evaluating a judge on a task from an audit (PPE, 15 settings) | `experiments/judge_evaluation.py` | `python reproduce.py judges` | `results/judge_evaluation/judge_evaluation.json`, `results/judge_evaluation/judge_single_table.tex` (Table 33) |

`small_pool_budgets.py` first replays every small-pool setting at `n = 512` and requires agreement with the stored Table 2 results to `1e-12`; cells at budgets of the main comparison (`n = 128` or `256`) are checked in the same way. It and the judge script run 1,000 audits per setting and label budget. The streams of the judge audits and of the rank allocations at budgets without a stream in `configs/random_seeds.json` are fixed in `configs/small_pool_seeds.json`; budgets shared with the main comparison reuse the streams in `configs/random_seeds.json`, and Whole-pool uses the deterministic rule in `experiments/fixed_seeds.py`. The complete set takes a few minutes on a laptop.

Appendix J.3 (Tables 27 and 28) fits predictions and allocations on a pilot sample that counts toward the label budget; run `python experiments/pilot_prediction.py --help` for its stages, and see `results/pilot_prediction/` for the records. [Additional experimental results](artifacts/additional_experiments.md) gives the complete protocol, both pilot fractions, and every result row. It also reports paired test-regret differences for budget selection with their Monte Carlo uncertainty, next to the eight-method comparison of Table 21.

## Seeds and numerical records

`experiments/` contains the scientific implementations. `configs/random_seeds.json` fixes the published random streams under descriptive experiment keys. `configs/small_pool_seeds.json` holds the streams of the judge audits and of the small-pool audits at budgets `2L`, `4L`, and `8L`. Result records retain conditional Monte Carlo standard errors; they should not be interpreted as uncertainty over independently collected datasets. New runs write to the corresponding `results/` directory, so keep a copy of the distributed numerical records when comparing a new environment.

## Attribution

The original code is released under the MIT License; see [LICENSE](LICENSE). The third-party Qwen evaluation files in `experiments/vendor_qwen_math/` retain their upstream MIT license and attribution; see [NOTICE.md](NOTICE.md). The upstream datasets listed in [DATA.md](DATA.md) remain subject to their own terms.
