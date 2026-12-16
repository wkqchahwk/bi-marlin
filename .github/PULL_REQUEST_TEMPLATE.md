## Summary

<!-- What changed and why. -->

## Invariance tests run

<!-- List the needle / boundary tests you ran, with results. -->

- [ ] CPU reference tests pass (`pytest tests/test_cpu_reference.py -q`)
- [ ] GPU invariance (needle) tests pass, incl. boundaries ±1 around chunk/config edges
- [ ] `fb2 == fb4` equivalence holds (adaptive-path configs are bit-identical)
- [ ] No kernel config is derived from runtime `M` (`fixed_m_blocks` respected)
- [ ] No atomics introduced; reduction order unchanged

## GPU tested?

<!-- GPU model, compute capability, driver, CUDA, torch/vLLM versions.
     Write "not applicable (CPU/docs only)" if no GPU was involved. -->

## Benchmark evidence

<!-- Required for any perf claim: same-session interleaved medians and raw
     JSON/logs. No single-run numbers. Write "n/a — no perf claim" if none. -->

## Checklist

- [ ] Change summary above explains the diff
- [ ] Tests added/updated for new behavior
- [ ] No new atomics, no config-by-M regressions
- [ ] Docs/`CHANGELOG.md` updated if behavior changed
