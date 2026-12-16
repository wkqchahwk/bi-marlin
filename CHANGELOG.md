# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [0.1.0] - 2026-12-16

Initial open-source release, published from the research archive
(`batch_invariant_kernels`, experiments through EXP17 and the A100/vLLM
end-to-end validation of 2026-12-16).

### Added

- Fixed-configuration Marlin FP8 W8A16 kernel (`bi_marlin`): launch config
  pinned host-side via `fixed_m_blocks` instead of derived from runtime
  batch size `M`, so a row's output is bit-identical regardless of batch
  composition (no atomics; fixed reduction order).
- Chunked path (`fb2c32`/`fb4c64` and friends) with `fb2 == fb4`
  bit-equivalence behind the adaptive dispatch.
- Virtual-parallel path constrained to `P0=1`, keeping the tile-to-row
  mapping a fixed bijection for every `M`.
- BF16 support via SM80 template instantiations (cross-compile verified;
  hardware-validated on A100/SM80).
- vLLM integration as a patch to the `Fp8LinearMethod`/Marlin path
  (end-to-end validated: greedy tokens and logprobs bit-identical between
  single and batched runs, matching stock vLLM tokens).
- CPU reference tests that run without a GPU, GPU needle/invariance tests,
  reproducible benchmarks (same-session interleaved medians, raw JSON).
- Apache-2.0 licensing with vendored-Marlin attribution
  (`THIRD_PARTY_NOTICES.md`, `NOTICE`, `bi_marlin/csrc/LICENSE.vllm-marlin`).
