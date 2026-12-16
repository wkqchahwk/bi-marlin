# Third-Party Notices

This document collects attribution for third-party software included in, or
used by, bi-marlin. The project's own code is licensed under Apache-2.0
(see `LICENSE`); third-party components keep their own licenses below.

## (a) Vendored Marlin kernel — vLLM (Apache-2.0)

The CUDA kernel sources under `bi_marlin/csrc/marlin/` are derived from the
Marlin kernel in [vLLM](https://github.com/vllm-project/vllm), itself
descended from the Marlin/GPTQ repacking lineage
(the original Marlin work for GPTQ weight repacking, later carried into
vLLM and related inference stacks).

- License: Apache License 2.0.
- Full license text preserved at `bi_marlin/csrc/LICENSE.vllm-marlin`
  (also reproduced as the project `LICENSE` at the repository root).
- Upstream project: https://github.com/vllm-project/vllm

Please see that file for the upstream copyright and license terms. Modified
files in the vendored tree carry prominent change notices per Apache-2.0
§4(b); see the local-patches summary below and `docs/design.md` for detail.

## (b) Other projects (not vendored)

These are integration targets or development/prototype dependencies. They
are **not** vendored into this repository and are distributed under their
own licenses, obtained separately by the user:

- **PyTorch** — runtime dependency for tensors, autograd, and the CUDA
  extension build. License: BSD-3-Clause.
  https://github.com/pytorch/pytorch
- **Triton** — was used only in early prototyping; it is **not** a shipped
  runtime dependency of bi-marlin. License: MIT.
  https://github.com/triton-lang/triton
- **vLLM** — integration target (patched `Fp8LinearMethod`/Marlin path);
  vLLM itself is not vendored beyond the Marlin kernel noted in (a).
  License: Apache-2.0.
  https://github.com/vllm-project/vllm

Users are responsible for complying with the licenses of any dependencies
they install (e.g. via `pip install -e ".[dev]"`).

## (c) Local patches to the vendored Marlin kernel

The vendored Marlin tree is **not** stock upstream. It carries local
modifications made to guarantee batch invariance — i.e. a row's output must
not depend on how many other rows share the batch. The changes are
documented in `docs/design.md`; in summary:

- **Host config fixed via `fixed_m_blocks`** — the launch configuration
  (grid/block partitioning) is pinned by a fixed host-side constant instead
  of being derived from the runtime batch size `M`. This is the central
  invariance fix: config never varies with `M`.
- **Atomics disabled** — no atomic accumulation, so reduction order cannot
  depend on scheduling or batch composition.
- **Virtual-parallel path with `P0=1`** — the virtual-parallel scheduling
  path is constrained to a single partitioning (`P0=1`) so tile-to-row
  mapping stays a fixed bijection independent of `M`.
- **BF16 SM80 instantiations** — additional BF16 template instantiations
  for SM80-class devices were added alongside the FP16 path.
- **Stages policy** — the pipelining `stages` parameter follows a fixed
  policy rather than an `M`-dependent auto-selection, so the kernel
  schedule is identical for every batch size at a given configuration.

Any further change to these points must pass the invariance (needle) tests
described in `CONTRIBUTING.md` before it can be merged.

## Project license

bi-marlin itself is distributed under the Apache License, Version 2.0.
See `LICENSE` for the full text and `NOTICE` for the attribution notice.
