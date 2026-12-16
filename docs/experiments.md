# Experiment index

A narrative index of the research experiments behind BI-Marlin: hypothesis, verdict, and where the evidence lives. This index is based **only** on the three shipped research summaries (`RESULTS_V4.md`, `RESULTS_EXP7.md`, `RESULTS_FINAL.md`) and the decision log (`DECISIONS.md`, especially D8, D10, D11; archived under [research/](research/DECISIONS.md)). No numbers have been invented: where a standalone report was not among those sources, this page says so explicitly instead of filling the gap.

## Timeline

### Triton prototype (v4) → rejected on performance

- **Hypothesis:** a from-scratch Triton kernel with a fixed config, fixed-size K-blocks, and a fixed-order merge can be both invariant and fast enough for decode parity.
- **Verdict:** *Rejected.* Correctness and invariance passed (max relative error 6.9e-04 vs FP32; needle and `M`-boundary sweeps bitwise clean), but effective bandwidth plateaued around **~10 GB/s** (≈4% of the measured 242 GB/s copy ceiling; 2.8 GB/s at `M=128`), i.e. 0.09–0.13x of a cached BF16 GEMM. Invariance was not the problem; the Triton abstraction level was.
- **Evidence:** `RESULTS_V4.md`.

### Fixed-config Marlin + row chunking (the "parallel=1" discovery)

- **Hypothesis:** Marlin's partitioning depends on `parallel = prob_m / m_block_size`. If rows are launched in fixed-size chunks no larger than one block, every launch stays at `parallel=1` and per-row accumulation order becomes `M`-independent — without touching the kernel core.
- **Verdict:** *Adopted (Solution A).* Measured the failure it fixes: single-launch invariance breaks at `M>=32` for `fb1` and `M>=128` for `fb4`. Chunked `fb1c16` and `fb4c64` showed **0 mismatches** across shapes and `M` in same-session interleaved measurement (median-of-medians). No single fixed config won everywhere (`fb1c16` best at `M<=16`, `fb4c64` elsewhere with a dip at `M=1/8` on 4096×4096), motivating an adaptive dispatch.
- **Evidence:** `RESULTS_EXP7.md`; DECISIONS D8.

### EXP8 / EXP10 / EXP11 — adaptive `fb2`/`fb4`, equivalence, invariance

- **Hypothesis:** adding `fb2c32` fills the gaps of `fb1`/`fb4`, and `fb2`/`fb4` — same thread tile (`thread_k=64`, `thread_n=256`), same `parallel=1` regime — are bitwise equal, so an `M`-keyed adaptive switch is safe.
- **Verdict:** *Adopted.* `fb2c32 == fb4c64` bitwise across shapes and `M` (spot-checked at `M=1, 37, 100, 256, 511`); adaptive parity ≥0.99 at `M<=128` (DECISIONS D10); needle sweeps all-pass including group-128+bias and padded shapes. Adaptive also became the policy that group-128 weights always use `fb2` (no `fb4`/group-128 instantiation).
- **Evidence:** consolidated into `RESULTS_FINAL.md` (its header cites `output_exp8`, `output_exp10`, `output_exp11` JSON). *Gap:* no standalone `RESULTS_EXP8/10/11.md` summary ships in the research archive — only the consolidated tables.

### Unnumbered trials — part1-only, concurrent streams, CUDA graphs, C++ chunk loop

- **Hypotheses:** (i) a part1-only template patch gives single-launch invariance directly; (ii) running chunks on concurrent streams hides launch gaps; (iii) CUDA graphs remove launch overhead; (iv) moving the chunk loop into C++ removes Python/cat overhead.
- **Verdicts:** (i) *Rejected* — invariant but 0.46–0.78x at small `M`. (ii) *Rejected* — invariant but slower (0.74–0.85x). (iii) *Rejected* — graphed ratios 0.73–0.91x, so launch overhead was not the gap. (iv) *Adopted as an implementation step* — bitwise-identical to the Python chunk loop, a few percent better at `M>=256`; the gap itself remained until virtual-parallel.
- **Evidence:** `RESULTS_FINAL.md` ("remaining gap") and DECISIONS D11.

### EXP15 — virtual-parallel P0=1 (adopted); P0>1 (rejected)

- **Hypothesis:** grouping row chunks *inside* the kernel with the partitioning pinned to a virtual `P0=1` gives single-launch invariance at full speed; larger `P0` might parallelize better.
- **Verdict:** `P0=1` *adopted* — single launch, ALL PASS invariance, `M=256` 0.97–1.01x on T4. `P0>1` *rejected* — slice bijection breaks at small `M`, corrupting boundary tiles.
- **Evidence:** `RESULTS_FINAL.md` virtual-parallel table; DECISIONS D11.

### EXP16 / EXP17 — repeatability and profiling of the remaining gap

- **Hypotheses:** (EXP16) the `M=256` virtual-parallel result repeats; (EXP17) the remaining gap is host/launch overhead rather than kernel scheduling.
- **Verdicts:** EXP16 repeated at 0.941–0.977x (session variance ≈±5% noted). EXP17 *refuted the overhead hypothesis*: single-kernel-time ratios moved with wall-clock ratios, confirming an in-kernel scheduling difference.
- **Evidence:** `RESULTS_FINAL.md` ("remaining gap"). *Gap:* no standalone EXP16/EXP17 files ship; figures above are the consolidated values.

### EXP18 / EXP20 — diagnosing the P0=2 failure

- **Hypotheses:** (EXP18) the `P0=2` vs `P0=1` output difference is lock/workspace reuse contamination; (EXP20) it is localized to boundary tiles.
- **Verdicts:** Both *refuted*. Fresh workspace reproduces the difference (EXP18), and the difference is ULP-level across **all** tiles — the grouping itself depends on `actual_parallel` (EXP20). Conclusion: `P0>1` is fundamentally non-invariant in this template, not a bug to patch around.
- **Evidence:** DECISIONS D11. *Gap:* no standalone EXP18/EXP20 summaries ship.

### EXP19 — fixed iters (rejected)

- **Hypothesis:** pinning `iters=k_tiles/2` (forcing `slice_count=2`) removes an `M`-dependent partition choice.
- **Verdict:** *Rejected and reverted.* Helped `M=256` on one shape, hurt `M=512`, and produced wrong answers where `part2 > gridDim` (coverage/bijection collapse; restored build re-verified ALL PASS). Root cause: the capacity condition `gridDim*iters >= part2*k_tiles` cannot hold for all shapes at fixed `slice_count=2`.
- **Evidence:** DECISIONS D11 (EXP19 entry). *Gap:* no standalone EXP19 summary ships.

### EXP21 / EXP22 / EXP23 — alternative schedules and tiles (all rejected)

- **Hypotheses:** (EXP21) a round-robin fixed-slice "mode2" schedule restores the bijection `P0=2` needs; (EXP22) a `(64,128,128)` tile config schedules better; (EXP23) combining mode2 with `P0=2` recovers large-`M` ground.
- **Verdicts:** All *rejected* (gated behind flags, not defaults). EXP21: correct/invariant but slower than mode1 everywhere (0.71–0.84x vs 0.92–0.99x at `M=256`). EXP22: correct/invariant but slower than `fb4` virtual everywhere (0.72–0.78x at `M=256`). EXP23: slower than mode1 where correct, and NaN + invariance failure on the `part2 > gridDim` shape.
- **Evidence:** DECISIONS D11. *Gap:* no standalone EXP21–23 summaries ship; ratios above are as recorded in D11.

### EXP24 — FP16 partial reduction (rejected)

- **Hypothesis:** storing global-reduce partials in FP16 cuts reduction traffic.
- **Verdict:** *Rejected.* With atomics forced off it deadlocks reproducibly on the first call (the same failure mode as `use_fp32_reduce=False`, which the binding rejects). FP32 reduction + atomics off remains the only supported combination.
- **Evidence:** DECISIONS D11 (EXP24 entry) and D9. *Gap:* no standalone EXP24 summary ships.

### BF16 on SM80 — cross-compile, then real A100 execution (adopted)

- **Hypothesis:** adding BF16/SM80 instantiations, selector, and bindings makes the same fixed-schedule design portable to Ampere+, including per-arch `stages` (Turing 2, Ampere+ 4) without affecting accumulation order.
- **Verdict:** *Adopted after hardware execution.* Cross-compilation first (11 symbols verified in the `sm_80` cubin; the BF16 test correctly SKIPs on T4), then **executed on a Vast.ai A100-PCIE-40GB: BF16 ALL PASS, FP16 regression ALL PASS**, with `stages` confirmed not to affect invariance. A100 parity ranges are tabulated in [results.md](results.md). (The Kaggle account could not supply SM80 hardware — A100/L4/H100 shapes all ran as T4 ×2; see DECISIONS D5b.)
- **Evidence:** `RESULTS_FINAL.md` A100 section; DECISIONS D11 (BF16/SM80 and SM80-stages entries).

### End-to-end vLLM patch (adopted for v1 scope)

- **Hypothesis:** capturing pre-repack FP8 weights in `process_weights_after_loading`, packing them once with `prepare_fp8_marlin`, and routing FP16 activations through `apply_adaptive_virtual` makes a real FP8 model batch-invariant without the per-call BF16 fallback — and faster than stock in the measured setup.
- **Verdict:** *Adopted (patch v1, FP16 default).* On Qwen3-0.6B-FP8 / A100: 112/112 layers patched, greedy tokens/logprobs bitwise identical alone vs batched, 32/32 tokens matching stock, batch-16 decode 934.9 vs 780.1 tok/s (1.20x). Fallback to the stock path is retained for pack failures and activation-dtype mismatches (`act_dtype`, FP16 by default).
- **Evidence:** `RESULTS_FINAL.md` e2e section; the research experiment script (`bi_e2e_experiment.py` in the archive) shows the patch mechanics.
- **Version:** the e2e run used vLLM 0.35.0 (recovered from the research archive's e2e log; see [vllm-integration.md](vllm-integration.md)). Exact PyTorch/CUDA patch versions remain unrecorded in the archive.

## Documentation gaps (honest list)

- Experiments **EXP1–EXP6, EXP9, EXP12–EXP14** have no summaries among the shipped files (`RESULTS_V4.md`, `RESULTS_EXP7.md`, `RESULTS_FINAL.md`, DECISIONS). Their data, if it survives anywhere, is in the research archive's raw `kaggle/output_*/` JSON, which is not shipped here. This index does not guess at their content.
- EXP8/10/11, EXP15–24, and the BF16/e2e runs are covered only through the consolidated `RESULTS_FINAL.md` tables and DECISIONS D10/D11 prose, as noted per entry above.
- What *is* fully supported by a shipped summary: the Triton v4 verdict, the EXP7 chunking measurement, the final T4 chunked/virtual tables, the A100 pass/fail outcomes and parity ranges, and the e2e numbers — all as consolidated in [results.md](results.md).
