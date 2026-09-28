# Additional experiments

This supplement gives the complete paid-prediction experiment and paired comparisons for budget selection. It reports saved experiments under their original protocols and includes every result row from the accompanying source tables.

## Paid prediction and residual allocation

Here $M$ is the number of inputs, $L$ is the number of ranked responses per input, $y_{ir}$ is the bounded outcome, and $a_{kr}$ is the known probability that rank $r$ is selected from a uniformly sampled set of $k$ responses. The fixed-corpus target is $\theta_k=M^{-1}\sum_{i,r}a_{kr}y_{ir}$. Envelope uses $q_r^{\mathrm{env}}=b_r/\sum_s b_s$, where $b_r=\max_k a_{kr}$. The probability simplex on the $L$ ranks is denoted by $\Delta_L$.

We compare three independent-query procedures at the same total cost $T$. Envelope uses all queries with $g=1/2$. The other two procedures spend $p=T/8$ or $T/4$ queries on an Envelope pilot, then use the remaining $T-p$ queries for estimation. The pilot fractions and fitting rules are common to all 22 settings: 15 PPE settings, four SummEval dimensions, and the three SAL releases. Small-pool experiments use $T=512$; SAL uses both $2L$ and $8L$. Each experiment has 1,000 replications.

### Learning predictions from judge scores

We use one common, low-capacity prediction rule across settings: six score-quantile bins, with duplicate boundaries merged. This fixes model complexity without tuning on the evaluation labels. In a bin containing $N_j$ pilot observations with outcome sum $S_j$, set $g_j=(S_j+2)/(N_j+4)$. This bounded estimate shrinks the pilot mean toward $1/2$, including in an empty bin. Let $g_{ir}$ denote the resulting prediction for corpus record $(i,r)$ and compute its exact, label-free target mean

$$
 G_k=\frac1M\sum_{i,r}a_{kr}g_{ir}.

$$

**Envelope + scores** keeps $q=q^{\mathrm{env}}$ for the subsequent queries. Each independently draws a pool $I_t$ uniformly and a rank $R_t$ from $q$, and returns

$$
 \widehat\theta_k=G_k+\frac1{T-p}\sum_{t=1}^{T-p}
 \frac{a_{kR_t}}{q_{R_t}}(y_{I_tR_t}-g_{I_tR_t}).

$$

The correction is conditionally unbiased given the pilot. Pilot observations affect fitting but are not reused in this correction; every pilot and subsequent query is charged, including repeated records. The paper’s “A paid pilot” argument in the Oracle analysis appendix gives the corresponding Envelope guarantee.

### Learning the allocation

**Pilot-MMV** uses the same pilot and predictor, and additionally learns the residual second moment at each rank. Write $N_r$ for the pilot count and $Q_r$ for its sum of squared fitted residuals. Group ranks by $\lfloor\log_2(L-r+1)\rfloor$. Let $\overline v_j$ be the mean squared pilot residual in group $j$, using the pooled pilot mean if that group is empty. Set

$$
 \widehat v_r=\max\left\{10^{-4},\frac{Q_r+4\overline v_{j(r)}}{N_r+4}\right\},
 \qquad q^{\mathrm{pilot}}\in\operatorname*{arg\,min}_{q\in\Delta_L}\max_k\sum_r\frac{a_{kr}^2\widehat v_r}{q_r}.

$$
This is a Neyman-type allocation for several residual means. For one target, the objective gives $q_r\propto a_{kr}\sqrt{\widehat v_r}$. Variance-adaptive stratified sampling studies the related problem of learning an allocation for one weighted mean [Carpentier, Munos, and Antos (2015)](https://www.jmlr.org/papers/v16/carpentier15a.html). Here the optimizer protects all candidate budgets. We use the dual solver in the paper’s “Allocation objectives and implementation” appendix, with a checked relative gap of at most $10^{-4}$ for each fitted objective. Pilot-MMV then uses the residual-corrected estimator above with its learned proposal.

The shared pilot and post-pilot pool draws pair the two learned procedures; shared uniform variables pair their rank draws. Complete outcomes are used only to evaluate accuracy. Table A1 gives collection summaries, and Table A2 gives paired differences at both pilot fractions and both SAL budgets. All fitting choices are fixed across settings. At pilot fraction $1/8$ and the main label budgets, the mean total-variation distance $\tfrac12\sum_r|q_r^{\mathrm{pilot}}-q_r^{\mathrm{env}}|$ is 0.106 on PPE, 0.279 on SummEval, and 0.160–0.174 on SAL. Fitting changes the proposals as well as the predictions. A pilot improves the final error only when its reduction in residual variation offsets the smaller correction sample. The paired results report this tradeoff without selecting a pilot fraction separately for each dataset.

### Table A1. Paid-pilot prediction and allocation fitting

Mean maximum error (×10³), with average within-setting Monte Carlo SEs in parentheses. PPE/SummEval use T=512, and SAL 1B uses T=2L. Both pilot fractions are retained.

| Method | p/T | PPE | SummEval | SAL 256 | SAL 1024 | SAL 2048 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Envelope | 0 | 45.6 (0.6) | 25.5 (0.4) | 55.8 (0.7) | 31.4 (0.3) | 23.4 (0.2) |
| Pilot-MMV | 1/8 | 51.0 (0.7) | 14.6 (0.2) | 56.2 (0.7) | 30.7 (0.3) | 22.3 (0.2) |
| Envelope + scores | 1/8 | 49.0 (0.6) | 14.6 (0.2) | 51.2 (0.6) | 29.2 (0.3) | 21.5 (0.2) |
| Pilot-MMV | 1/4 | 54.5 (0.7) | 14.6 (0.2) | 58.1 (0.7) | 32.7 (0.4) | 23.9 (0.3) |
| Envelope + scores | 1/4 | 52.6 (0.7) | 14.6 (0.2) | 54.0 (0.6) | 31.4 (0.4) | 22.9 (0.3) |

### Table A2. Paired paid-learning differences

Error differences against Envelope, multiplied by 10³. Each entry is a mean ±1.96 paired Monte Carlo SE. Negative values favor the learned procedure. E+S denotes Envelope + scores; P-MMV denotes Pilot-MMV. PPE and SummEval use T=512; both SAL budgets are shown.

| Setting | E+S, p/T=1/8 | P-MMV, 1/8 | E+S, 1/4 | P-MMV, 1/4 |
| --- | ---: | ---: | ---: | ---: |
| GPQA / Armo | +3.5±0.8 | +5.8±1.5 | +7.2±1.0 | +8.2±1.6 |
| GPQA / Sky | +3.7±0.8 | +4.9±1.4 | +7.7±1.1 | +9.1±1.5 |
| GPQA / Intern | +3.2±0.7 | +5.1±1.5 | +7.0±1.0 | +9.8±1.5 |
| IFEVAL / Armo | +4.1±0.8 | +6.1±1.3 | +8.1±1.0 | +9.7±1.5 |
| IFEVAL / Sky | +3.4±0.8 | +5.5±1.3 | +7.7±1.0 | +8.8±1.4 |
| IFEVAL / Intern | +3.7±0.8 | +6.6±1.4 | +7.9±1.0 | +9.9±1.4 |
| MATH / Armo | +2.3±0.8 | +4.2±1.5 | +5.8±1.1 | +7.6±1.5 |
| MATH / Sky | +2.1±0.8 | +4.1±1.5 | +5.0±1.0 | +6.9±1.5 |
| MATH / Intern | +3.1±0.8 | +4.8±1.5 | +6.4±1.0 | +8.9±1.5 |
| MBPP PLUS / Armo | +3.7±0.8 | +5.9±1.4 | +7.0±1.0 | +9.2±1.5 |
| MBPP PLUS / Sky | +3.9±0.7 | +5.6±1.4 | +7.0±1.0 | +8.9±1.6 |
| MBPP PLUS / Intern | +3.3±0.8 | +5.7±1.4 | +6.8±1.0 | +9.2±1.5 |
| MMLU PRO / Armo | +3.5±0.8 | +4.9±1.3 | +6.5±1.0 | +9.0±1.4 |
| MMLU PRO / Sky | +2.7±0.8 | +4.0±1.4 | +6.3±1.0 | +7.4±1.5 |
| MMLU PRO / Intern | +3.5±0.8 | +6.6±1.4 | +7.8±1.0 | +9.7±1.5 |
| SAL 1024 (T=2,048) | -2.2±0.6 | -0.7±0.8 | -0.0±0.7 | +1.3±0.9 |
| SAL 1024 (T=8,192) | -1.0±0.3 | -0.7±0.4 | +0.1±0.3 | +0.5±0.4 |
| SAL 2048 (T=4,096) | -1.9±0.4 | -1.1±0.6 | -0.5±0.5 | +0.5±0.6 |
| SAL 2048 (T=16,384) | -0.6±0.2 | -0.8±0.3 | +0.2±0.2 | +0.2±0.3 |
| SAL 256 (T=512) | -4.7±1.0 | +0.4±1.7 | -1.8±1.3 | +2.2±1.7 |
| SAL 256 (T=2,048) | -3.3±0.5 | -2.1±0.8 | -1.2±0.6 | -0.5±0.8 |
| Sum / coherence | -5.8±0.6 | -5.0±0.7 | -4.6±0.7 | -3.3±0.8 |
| Sum / consistency | -13.8±0.8 | -15.3±0.8 | -15.0±0.8 | -17.2±0.8 |
| Sum / fluency | -16.3±0.8 | -16.0±0.8 | -16.8±0.9 | -16.6±0.9 |
| Sum / relevance | -7.9±0.6 | -7.3±0.6 | -7.2±0.6 | -6.8±0.7 |

The judge abbreviations in Table A2 are Armo = ArmoRM-Llama3-8B-v0.1, Sky = Skywork-Reward-Llama-3.1-8B, and Intern = internlm2-1_8b-reward. “Sum” denotes SummEval. The three SAL pool sizes use the Llama 1B collection.

For a paired error entry, let $D_j$ be the learned procedure’s maximum error minus Envelope’s maximum error in audit replication $j$. Its displayed center is $10^3\overline D$, and its displayed half-width is $1.96\times10^3 s_D/\sqrt{1000}$. These are conditional Monte Carlo comparisons over audit randomization. Table A1 averages the setting-level means and setting-level SEs within each collection; its SE column is not a standard error across independent datasets. All pilot fractions and settings are retained, including those for which paying for a predictor increases error.

The implementation and saved records are available in [`experiments/pilot_prediction.py`](../experiments/pilot_prediction.py) and [`results/pilot_prediction/`](../results/pilot_prediction/). The reference cited above is Alexandra Carpentier, Rémi Munos, and András Antos, “Adaptive Strategy for Stratified Monte Carlo Sampling,” *Journal of Machine Learning Research* 16(68), 2231–2271 (2015).

## Paired test-utility regret for budget selection

### Protocol and interpretation

These comparisons use the nine task–generator–judge configurations listed below. Every configuration has 100 random partitions of inputs into audit and test sets, with 20 audits per partition. MATH500 uses 250 audit and 250 test inputs; GSM8K uses 659 audit and 660 test inputs. All responses to an input remain on one side of the partition, and matched configurations share the input partitions. Rank allocations use shared within-rank audit randomization. The compared distinct-label budgets are $n=2L$ and $n=8L$.

For each audit, a method chooses the smallest integer budget maximizing its estimated audit-set utility, with numerical tolerance $10^{-12}$:

$$
\widehat k=\min\arg\max_{1\leq k\leq L}
\{\widehat\theta_{\mathrm A}(k)-c_k\},\qquad
c_k=\rho\frac{k-1}{L-1},\qquad \rho=0.1.

$$

Only audit-set labels enter this choice. Complete test outcomes evaluate its test utility regret:

$$
R_{\mathrm{test}}(\widehat k)=
\max_{1\leq k\leq L}\{\theta_{\mathrm{test}}(k)-c_k\}
-\{\theta_{\mathrm{test}}(\widehat k)-c_{\widehat k}\}.

$$

The price is a candidate-count cost in quality units: using $L$ candidates costs ten percentage points of accuracy. The numerical supplement retains all five prices, $\rho\in\{0,0.025,0.05,0.1,0.2\}$; Table A3 uses the prespecified primary price 0.1.

For method $m$, compute the paired difference within split $s$ after averaging its 20 audit replications:

$$
D_s=\frac1{20}\sum_{j=1}^{20}
\left[R_{s,j}^{(m)}-R_{s,j}^{(\mathrm{Envelope})}\right],
\qquad \overline D=\frac1{100}\sum_{s=1}^{100}D_s,
\qquad \operatorname{MCSE}(\overline D)=\frac{s_D}{\sqrt{100}}.

$$

Table A3 displays $100\overline D\;\pm\;1.96\times100\operatorname{MCSE}(\overline D)$ in **percentage points**. Positive values favor Envelope; negative values favor the comparator. Each interval concerns one configuration, one label budget, and one comparison. These approximate intervals are unadjusted for multiple comparisons. Their uncertainty measures Monte Carlo precision across partitions conditional on the released inputs; overlapping partitions and repeated judges do not create new independent questions.

The main budget-comparison table reports each method’s **absolute mean regret** with its own Monte Carlo SE. Table A3 instead reports a **paired difference from Envelope**, with 1.96 times the paired SE as its half-width. It uses the same decisions and test outcomes; the paired uncertainty is computed from the differences and cannot be obtained by subtracting or visually comparing the two marginal SEs. The main dot plot displays the nine configuration means and their arithmetic average, while Table A3 retains the configuration-specific paired comparisons.

### Configuration key

| ID | Task | Generator | Judge | L |
| --- | --- | --- | --- | ---: |
| 1 | MATH500 | Llama 1B | PRM_D | 2048 |
| 2 | MATH500 | Llama 3B | PRM_D | 2048 |
| 3 | MATH500 | DeepSeek 7B | ORM_D | 1024 |
| 4 | MATH500 | DeepSeek 7B | ORM_M | 1024 |
| 5 | MATH500 | Mistral 7B | ORM_M | 1024 |
| 6 | MATH500 | Mistral 7B | PRM_M | 1024 |
| 7 | GSM8K | DeepSeek 7B | ORM_D | 1024 |
| 8 | GSM8K | DeepSeek 7B | ORM_M | 1024 |
| 9 | GSM8K | Mistral 7B | ORM_M | 1024 |

Subscripts D and M identify DeepSeek and Mistral training data for the Llama3.1-8B reward-model checkpoints. ORM denotes an outcome reward model; PRM denotes a process reward model. SAL’s PRM score uses the last step, and RLHFlow’s PRM score uses the step mean. Full configuration metadata are retained in [`results/large_pool/manifest.json`](../results/large_pool/manifest.json).

### Table A3. Comparator minus Envelope test regret

Mean ±1.96 paired Monte Carlo SE, in percentage points, at $\rho=0.1$. Both label budgets and all four original comparator columns are retained. Values rounded to 0.000 remain exactly as in the source table.

| ID | n/L | Harmonic | Grid-mixture | MMV | GW |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1 | 2 | -0.003 ± 0.011 | -0.001 ± 0.011 | +0.021 ± 0.017 | 0.000 ± 0.012 |
| 2 | 2 | -0.002 ± 0.009 | -0.001 ± 0.009 | -0.002 ± 0.014 | +0.003 ± 0.010 |
| 3 | 2 | -0.019 ± 0.017 | -0.005 ± 0.015 | +0.007 ± 0.019 | -0.026 ± 0.015 |
| 4 | 2 | +0.009 ± 0.015 | +0.008 ± 0.012 | +0.022 ± 0.017 | -0.004 ± 0.014 |
| 5 | 2 | +0.015 ± 0.014 | +0.017 ± 0.013 | +0.013 ± 0.015 | +0.010 ± 0.010 |
| 6 | 2 | -0.004 ± 0.014 | +0.001 ± 0.013 | 0.000 ± 0.016 | -0.001 ± 0.013 |
| 7 | 2 | -0.020 ± 0.010 | -0.012 ± 0.009 | -0.008 ± 0.007 | +0.006 ± 0.006 |
| 8 | 2 | -0.017 ± 0.011 | -0.021 ± 0.010 | -0.012 ± 0.008 | +0.002 ± 0.005 |
| 9 | 2 | -0.025 ± 0.011 | -0.011 ± 0.010 | -0.009 ± 0.008 | +0.004 ± 0.009 |
| 1 | 8 | -0.011 ± 0.004 | -0.013 ± 0.005 | +0.027 ± 0.008 | 0.000 ± 0.003 |
| 2 | 8 | -0.009 ± 0.003 | -0.012 ± 0.003 | +0.011 ± 0.006 | +0.003 ± 0.004 |
| 3 | 8 | -0.006 ± 0.008 | -0.013 ± 0.008 | +0.023 ± 0.010 | 0.000 ± 0.006 |
| 4 | 8 | -0.017 ± 0.007 | -0.021 ± 0.008 | +0.021 ± 0.011 | -0.002 ± 0.007 |
| 5 | 8 | -0.006 ± 0.007 | -0.011 ± 0.008 | +0.016 ± 0.012 | 0.000 ± 0.005 |
| 6 | 8 | -0.011 ± 0.004 | -0.010 ± 0.004 | +0.015 ± 0.007 | -0.002 ± 0.004 |
| 7 | 8 | -0.006 ± 0.002 | -0.008 ± 0.002 | +0.002 ± 0.002 | -0.001 ± 0.002 |
| 8 | 8 | -0.006 ± 0.003 | -0.007 ± 0.003 | +0.001 ± 0.003 | -0.001 ± 0.002 |
| 9 | 8 | -0.011 ± 0.005 | -0.011 ± 0.005 | 0.000 ± 0.005 | -0.001 ± 0.003 |

At $n=8L$, Harmonic and Grid-mixture have lower mean regret than Envelope in all nine configurations, by 0.006–0.017 and 0.007–0.021 percentage points, respectively. Some displayed paired intervals include zero. These results concern the chosen candidate budget; full-curve error also measures inaccuracies at candidate counts that the decision does not select.

The complete absolute-regret table remains in [`tables/budget_comparisons.tex`](../tables/budget_comparisons.tex). The paired table is also retained in [`tables/budget_paired.tex`](../tables/budget_paired.tex), and its unrounded split-level summaries are in [`results/budget_explicit_allocations/summary.json`](../results/budget_explicit_allocations/summary.json). Original six-method decisions are retained in [`results/large_pool/heldout/`](../results/large_pool/heldout/); the Harmonic and Grid-mixture decisions and replayed Envelope control are retained in [`results/budget_explicit_allocations/`](../results/budget_explicit_allocations/).

## Archived source and transcription

The original paid-prediction subsection is preserved verbatim in [`archive/paid_prediction_and_paired_regret/learning_v11_H2.tex`](archive/paid_prediction_and_paired_regret/learning_v11_H2.tex). Its two result tables and the original paired-regret table are preserved byte for byte in the same archive’s [`tables/`](archive/paid_prediction_and_paired_regret/tables/) directory. The subsection’s relative `tables/...` inputs resolve from that archive directory; its remaining labels and custom notation refer to the paper and it is not a standalone LaTeX document. [`source_manifest.json`](archive/paid_prediction_and_paired_regret/source_manifest.json) records source hashes and the extraction boundary. Every displayed numeric entry, sign, uncertainty multiplier, setting, and budget is retained in the Markdown tables above.
