# Results

This directory holds **summaries only**. The consolidated measurements — T4 chunked and virtual-parallel parity tables, A100 (SM80) results, and the end-to-end vLLM run, with methodology and environment notes — live in [../docs/results.md](../docs/results.md). The experiment-by-experiment provenance (which summary/decisions each number traces to, and where the gaps are) is in [../docs/experiments.md](../docs/experiments.md).

## What is intentionally not here

The raw per-experiment artifacts from the research phase — JSON result files, profiler dumps, and server logs (the research archive's `kaggle/output_*/` trees, e.g. `bi_exp7_results.json`, `e2e_patched.json`, `bf16_test.log`) — are **not shipped** in this repository. They are bulky, machine-specific, and superseded for readers by the consolidated tables in `docs/results.md`, which cite those files by name where a number depends on them.

## Reproducing

To regenerate comparable numbers on your own hardware:

1. Use the benchmark entry points shipped under `benchmarks/` in this repository (same-session interleaved comparison against auto Marlin, median-of-medians — see the methodology note in [../docs/results.md](../docs/results.md)).
2. Record your environment (GPU/SM, driver, PyTorch/vLLM versions) alongside any numbers you publish; cross-environment parity ratios are not directly comparable.
3. For invariance claims, run the needle test (needle row alone vs front/back with 100x filler, swept over `M`) and report bitwise equality, not just error magnitudes.

Historical note: the original research measurements were taken on a Kaggle Tesla T4 ×2 (SM75; A100/L4 shapes were substituted by the platform) and a Vast.ai A100-PCIE-40GB (SM80). See the environment notes in [../docs/results.md](../docs/results.md).
