# Data sources and preparation

The repository downloads benchmark files from their publishers. Source records are fixed in `configs/data_sources.json`, including hashes, so each experiment uses a specified snapshot. Dataset access remains subject to the upstream terms. Public availability and an upstream software license do not by themselves establish a redistribution license for every underlying benchmark.

| Corpus | Official source | Preparation |
|---|---|---|
| PPE | [PPE repository](https://github.com/lmarena/PPE), [released result data](https://huggingface.co/datasets/lmarena-ai/ppe-result-data) | Join the released outcome vectors and reward-model scores for MATH, MMLU-Pro, GPQA, IFEval, and MBPP+; preserve all specified generator/judge settings. |
| SummEval / G-Eval | [SummEval](https://github.com/Yale-LILY/SummEval), [G-Eval](https://github.com/nlpyang/geval) | Join the released human aggregate ratings to the GPT-4 ratings by document and system; normalize the specified scales. |
| WMT22 | [WMT MQM](https://github.com/google/wmt-mqm-human-evaluation), [GEMBA](https://github.com/MicrosoftTranslator/GEMBA) | Keep non-reference systems with complete MQM and both GPT-4 scores; use `clip(1+MQM/25,0,1)` for the human outcome. |
| SAL 1B | [Released completions](https://huggingface.co/datasets/HuggingFaceH4/Llama-3.2-1B-Instruct-best-of-N-completions) | Use the specified seed, candidate-pool sizes, last-step score aggregate, and pinned outcome checker. |
| SAL 3B | [Released completions](https://huggingface.co/datasets/HuggingFaceH4/Llama-3.2-3B-Instruct-best-of-N-completions) | Use the 2,048-candidate release specified in `configs/large_pool_design.json`. |
| RLHFlow | [Reward modeling project](https://github.com/RLHFlow/RLHF-Reward-Modeling/tree/main/math-rm), [publisher datasets](https://huggingface.co/RLHFlow) | Use the seven fixed dataset IDs and revisions in `configs/large_pool_design.json`, released outcome labels, and specified ORM/PRM score aggregation. |

PPE combines benchmarks with distinct upstream terms; no blanket dataset redistribution permission is asserted here. SummEval's repository carries an MIT license and distinguishes its released summaries/annotations from source articles. G-Eval carries an MIT license, WMT MQM an Apache-2.0 license, and the Qwen evaluation code an MIT license. The model/completion datasets and GEMBA data should be checked under their own published terms. This code distribution includes derived aggregate experimental results, not the original benchmark text or full score/label arrays.

The acquisition script downloads data files only. It does not execute remote code. The included mathematics evaluator is pinned to the upstream commit recorded in `NOTICE.md`. SAL checker outputs may be affected by timeout behavior on unusually slow hardware; status counts are written alongside the prepared arrays. Reproducing audits from an existing prepared corpus avoids repeating that source-label step.

Prepared arrays store outcomes `Y` and judge scores `S` with increasing judge rank: the last column is the candidate preferred by the judge. Source-specific tie rules are explicit in the preparation code. Each cached array's hash is recorded when its manifest is built. Row identities are used for input splits and alignment; test-set labels are accessed only after the corresponding budget choices are formed.
