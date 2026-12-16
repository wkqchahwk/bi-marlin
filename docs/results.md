# Results (consolidated)

This page consolidates the measurements from the research phase into one place. The original summary files were `RESULTS_FINAL.md`, `RESULTS_V4.md`, and `RESULTS_EXP7.md` in the research archive; the raw per-experiment JSON logs (the archive's `kaggle/output_*/` directories) are **not shipped** with this repository — see [../results/README.md](../results/README.md). Every number below is copied from those summaries; nothing here is a new measurement.

## Methodology

- **Same-session interleaved measurement.** Invariant and auto-Marlin runs were alternated within a single session (auto / candidate / auto / …), and ratios are reported as **median-of-medians** (e.g. 20 rounds per round-robin, expressed relative to auto Marlin in the same session). This guards against thermal/clock drift between sessions, which was observed at roughly ±5%.
- **Needle test (invariance definition).** One *needle* row is placed alone, and again at the front and at the back of a batch filled with *filler* rows (random values plus 100x-scaled variants), across a sweep of `M` (1…512, including tile boundaries). The test passes only if the needle row's output is **bitwise identical** (`torch.equal`) in every placement. A single mismatch at any `M` is a failure. The 100x filler is what exposes any dependence on a whole-batch statistic such as a dynamic per-tensor activation scale. Diagram: [../assets/diagrams/invariance-needle.mmd](../assets/diagrams/invariance-needle.mmd).
- **Accuracy (diagnostic only).** Relative error vs an FP32 reference was ≤ 4.5e-3 across shapes on T4. Accuracy is *not* the acceptance criterion — bitwise self-consistency is (see [design.md](design.md)); accuracy is reported only to catch catastrophic accumulation problems.

## (a) T4 chunked adaptive parity (FP16, SM75)

Environment: Kaggle Tesla T4 (see environment notes below). Adaptive dispatch: `fb2` (32-row chunks) for `M <= 32`, `fb4` (64-row chunks) above. Ratio vs auto Marlin, > 1.0 means the invariant path is faster.

| Shape (N×K) | M=1 | M=8–16 | M=32 | M=64 | M=128 | M=256 | M=512 |
|---|---|---|---|---|---|---|---|
| 4096×4096 | 1.19–1.51 | 1.50 | 1.38–1.40 | 1.31–1.41 | 1.02–1.08 | 0.88–0.93 | 0.80 |
| 11008×4096 | 1.27–1.35 | 1.20–1.33 | 1.27–1.30 | 1.21–1.23 | 0.99–1.00 | 0.92–0.94 | 0.89 |
| 4096×11008 | 1.28–1.34 | 1.26–1.30 | 1.28 | 1.22–1.24 | 1.00–1.03 | 0.97–1.00 | — |

Reading: at decode-relevant batch sizes (`M <= 128`) the adaptive chunked path is at or above auto-Marlin parity in every tested shape (≥ 0.99, mostly 1.0–1.4x). The deficit appears at `M=256` and grows at `M=512`.

## (b) T4 virtual-parallel parity (FP16, SM75, P0=1, single launch)

The recommended single-launch path (`apply_adaptive_virtual`, EXP15) closes most of the chunked path's large-`M` gap:

| Shape (N×K) | M=1 | M=32 | M=64 | M=128 | M=256 | M=512 |
|---|---|---|---|---|---|---|
| 4096×4096 | 1.15 | 1.31 | 1.29 | 1.05 | 0.98 | 0.90 |
| 11008×4096 | 1.22 | 1.26 | 1.25 | 1.03 | 0.97 | 0.94 |
| 4096×11008 | 1.24 | 1.24 | 1.21 | 1.05 | 1.01 | 0.90 |

Including repeat measurements (EXP16), `M=256` lands in the 0.94–1.01x band. A profiler check (EXP17) showed the single-kernel-time ratio moving in the same direction as the wall-clock ratio, i.e. the remaining gap is kernel scheduling, not launch overhead.

## (c) A100 (SM80) BF16 + FP16

Environment: Vast.ai A100-PCIE-40GB (SM80).

- **BF16: ALL PASS** — accuracy, `fb2 == fb4` bitwise equivalence, and needle invariance.
- **FP16 regression: ALL PASS** on the same hardware.
- **Parity (exp15 run, `stages=4`)** vs auto Marlin:

| M range | Parity |
|---|---|
| 1–64 | 0.94–1.42x |
| 128 | 0.76–1.04x |
| 256 | 0.53–0.90x |
| 512 | 0.49–0.79x |

BF16 execution on real SM80 hardware is therefore validated for the *kernel*; note the vLLM integration patch defaults to FP16 (`act_dtype`) and the measured e2e setup was FP16 (see [vllm-integration.md](vllm-integration.md)). The A100 large-`M` gap is wider than on T4 because auto Marlin gains more from its `stages=4` + 108-SM schedule at large `M` — again, the fixed schedule's price, now larger.

## (d) End-to-end vLLM

Setup: Qwen3-0.6B-FP8 (block-128 FP8), FP16, greedy decoding, `VLLM_BATCH_INVARIANT=1` with the BI-Marlin patch, vLLM 0.35.0 (recovered from the research archive log), on the A100 above.

| Check | Result |
|---|---|
| FP8 layers patched | **112 / 112** |
| Greedy tokens alone vs in-batch | bitwise identical |
| Greedy logprobs alone vs in-batch | bitwise identical |
| Tokens vs stock (BI-off) | **32 / 32 match** |
| Decode throughput, batch 16 | **934.9 tok/s (patched) vs 780.1 tok/s (stock) = 1.20x** |

The 1.20x is specific to this measured setup (model, batch 16 × 128 tokens, this GPU); it is reported as a data point, not a general speed claim. It is consistent with the mechanism in [design.md](design.md): the patched path reads FP8 weights directly instead of materializing BF16 weights on every call.

## Environment notes

- **Kaggle T4 (primary measurements).** The research requested A100/L4 shapes on Kaggle, but a probe showed those shapes being substituted with **Tesla T4 ×2 (SM75, 40 SMs, ~15.6 GB each)** — the account had no entitlement to the requested shapes. All "T4" numbers above are from that real SM75 hardware (measured copy bandwidth ~242 GB/s, read+write combined, used as the roofline reference; the rejected Triton prototype reached only ~10 GB/s of it). Because of this substitution, SM80 validation had to wait for other hardware.
- **Vast A100-PCIE-40GB (SM80).** Used for the BF16/FP16 execution tests, the A100 parity runs, and the end-to-end vLLM test. 108 SMs.

## What was NOT shown

- **Prefill parity.** Prefill invariance is within the tested scope, but no prefill speed parity vs stock is claimed or measured as a target. Decode is the project's regime.
- **Large-`M` parity at 1.0x.** At `M=256`/`512` the invariant path trails auto Marlin on both GPUs (worst on A100). This is a known, measured limitation, not an oversight.
- **Dynamic per-tensor activation scale invariance.** Impossible by construction (the scale is a whole-batch statistic); not claimed anywhere. Static weight scales and per-token/block scales are the supported schemes.
- **BF16 through the vLLM patch (end-to-end).** The kernel's BF16 path is validated on A100, and the patch function accepts an `act_dtype`, but the measured e2e setup used the FP16 default; BF16 activations fall back to stock under that default.
- **Other GPUs / FP8-tensor-core parts.** No results on Hopper/Blackwell-class parts, where upstream CUTLASS FP8 batch-invariant paths exist and the tradeoff differs.
- **Provenance of every EXP number.** Some intermediate experiment reports exist only as consolidated tables in the original `RESULTS_FINAL.md`; the raw JSON/logs were kept in the research archive (`kaggle/output_*/`) and are not shipped here. See [experiments.md](experiments.md) for which numbers trace to which summary file, and where the gaps are.

## Post-v0.1.0 updates (EXP16–EXP24)

- **Repeatability (EXP16, T4):** virtual-path ratios at M=256 were 0.941–0.977 and at M=512 0.889–0.924 in a fresh session — consistent with EXP15 within session variance (±5%).
- **A100 parity with stages=4 (EXP15-A100):** M=256 ratios 0.53–0.90 and M=512 ratios 0.49–0.79 across shapes; on A100 the auto kernel's larger SM count and deeper pipeline widen the large-M gap relative to T4. M≤64 remains ≥0.94.
- **Rejected variants (all measured, see DECISIONS D11):** part1-only scheduling, concurrent-stream chunking, CUDA graphs, virtual P0>1 (slice bijection breakage), fixed iters=k_tiles/2 (capacity violation for part2>gridDim shapes), round-based mode2 (correct but slower), (64,128) tile config (slower), FP16 partial reduction (deadlocks with atomics off; rejected at bind time).
