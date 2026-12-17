# Third-party attribution

`experiments/vendor_qwen_math/` contains the unchanged evaluation files `grader.py`, `parser.py`, `utils.py`, and `examples.py` from the [Qwen2.5-Math evaluation repository](https://github.com/huggingface/Qwen2.5-Math/tree/3feffd31fed6fafcb3e034b667b7d9319c68df8b/evaluation), commit `3feffd31fed6fafcb3e034b667b7d9319c68df8b`. Its MIT license is retained in that directory. The SAL wrapper uses these files with an expression guard and a three-second timeout, as specified in the experiment protocol. The wrapper does not modify the upstream source files.

Dataset publishers, source URLs, revisions, and byte hashes are recorded in `DATA.md`, `configs/data_sources.json`, and `configs/large_pool_design.json`. Those files identify the public provenance of the evidence; their external project and author names are third-party attribution.

The original code in this repository is released under the MIT License in `LICENSE`. That license does not cover third-party material: the files in `experiments/vendor_qwen_math/` keep their upstream MIT license, and the datasets listed in `DATA.md` keep their own terms.
