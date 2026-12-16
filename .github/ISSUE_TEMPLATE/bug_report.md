---
name: Bug report
about: Report incorrect results, a crash, or an invariance violation
title: ""
labels: bug
---

## Environment

- GPU model / compute capability (e.g. T4 / SM75, A100 / SM80):
- Driver version:
- CUDA toolkit (`nvcc --version`):
- PyTorch version:
- vLLM version (if using the integration patch):
- bi-marlin version / commit:
- OS:

## Shape and inputs

- Weight shape (K x N) and dtype (FP8 / FP16 / BF16):
- Batch size `M`:
- Configuration used (e.g. `fb2c32`, `fb4c64`, adaptive):

## What happened

<!-- Wrong results, crash, or batch-dependent output? Paste the error /
     the mismatching values. For invariance bugs, say which rows differ
     between the single-row and batched runs. -->

## Reproduction script

<!-- Minimal script that reproduces the problem. -->

```python

```
