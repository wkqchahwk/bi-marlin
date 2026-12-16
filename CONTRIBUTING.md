# Contributing to bi-marlin

Welcome — contributions in English and Korean are both welcome.
기여를 환영합니다! 한국어 이슈·PR도 환영합니다.

bi-marlin is a research CUDA kernel: a batch-invariant fixed-configuration
variant of the Marlin FP8 W8A16 kernel. Please read the invariance rules
below before touching kernel code — they are the point of the project.

## Development setup

Requirements:

- Python >= 3.10
- CUDA toolkit matching your PyTorch build (`nvcc` on `PATH`)
- A CUDA GPU for kernel tests (SM75+ for FP16; SM80+ for BF16). CPU
  reference tests run anywhere.

```bash
git clone https://github.com/bi-marlin/bi-marlin.git
cd bi-marlin
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install torch   # CUDA build matching your toolkit, if not already installed
pip install --no-build-isolation -e ".[dev]"   # builds the CUDA extension; plain -e . falls back to JIT on first use
pre-commit install               # optional, recommended
```

## Code style

- Python: [ruff](https://github.com/astral-sh/ruff), line length 100
  (`ruff check .`, `ruff format .`). Run `pre-commit run --all-files`
  before pushing.
- CUDA/C++: match the surrounding vendored-Marlin style; keep diffs small
  and call out every deviation from upstream in the PR description.
- Keep commits focused; reference the issue they address.

## The invariance rules (non-negotiable)

The whole point of bi-marlin is that a row's output bits must not depend
on the batch it happens to run in. Every change must preserve:

1. **Never derive kernel config from runtime `M`.** The launch
   configuration is fixed host-side (`fixed_m_blocks`). No branching on
   batch size to pick tile counts, stages, or partitioning.
2. **No atomics.** No atomic accumulation or any other nondeterministic
   reduction. Reduction order is fixed by the kernel schedule.
3. **Fixed-size partitioning.** Work is partitioned in fixed-size blocks;
   the tile-to-row mapping (`P0=1` in the virtual-parallel path) must stay
   a fixed bijection, independent of `M`.
4. **Config changes need needle tests.** Any change that can affect
   numerics must pass:
   - needle tests at the boundaries ±1 around every chunk/config edge
     (a distinctive row run alone, at the front, and behind large filler),
   - `fb2 == fb4` bit-equivalence across the adaptive-path configurations,
   - the full CPU reference suite (`pytest tests/test_cpu_reference.py -q`)
     — always, on every PR;
   - the GPU tests, whenever a GPU is available.
5. **Perf claims need benchmark evidence.** Same-session interleaved
   medians (candidate and baseline interleaved in one session) plus the
   raw JSON/logs. Single-run numbers are not accepted as evidence.

## Pull-request process

1. Fork, branch from `main`, keep the change focused.
2. Run CPU tests always; run GPU tests when you have a GPU. Fill in the PR
   template honestly (invariance tests run, GPU tested?, bench evidence).
3. Update `CHANGELOG.md` under *Unreleased* if behavior changed.
4. A maintainer reviews for invariance regressions first, style second.

## License and sign-off

bi-marlin is licensed under the Apache License, Version 2.0 (see
`LICENSE`); the vendored Marlin kernel keeps its upstream Apache-2.0 terms
(`bi_marlin/csrc/LICENSE.vllm-marlin`, see `THIRD_PARTY_NOTICES.md`).
By contributing you agree your contribution is licensed under Apache-2.0.

A DCO-style sign-off is encouraged but not required:

```
Signed-off-by: Your Name <you@example.com>
```

Add it with `git commit -s`.
