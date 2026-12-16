# bi-marlin

![License: Apache-2.0](https://img.shields.io/badge/License-Apache_2.0-blue.svg)
![Python >= 3.10](https://img.shields.io/badge/Python-%3E%3D3.10-blue.svg)
![CUDA SM75 / SM80+](https://img.shields.io/badge/CUDA-SM75%20%2F%20SM80%2B-orange.svg)
![Status v0.1.0](https://img.shields.io/badge/Status-v0.1.0-green.svg)

**Batch-Invariant FP8 W8A16 Marlin Kernels for vLLM** — a fixed-configuration Marlin GEMM whose per-row output is bitwise independent of batch size, row position, and the other rows in the batch (for the configurations covered by its tests).

## 한국어 요약

BI-Marlin은 vLLM의 `VLLM_BATCH_INVARIANT=1` 모드에서 Marlin FP8 경로가 호출마다 역양자화(dequant) fallback으로 빠지는 문제를, 고정 설정 Marlin과 가상 병렬(`P0=1`) 단일 런치로 해결하려는 커널입니다. 같은 `PackedFP8` 가중치와 같은 함수를 사용하면 행 출력이 배치 크기·행 위치·다른 행(filler)과 무관하게 비트 단위로 동일합니다(지원 구성 범위 내). vLLM 패치는 활성화 dtype을 기본으로 자동 탐지(FP16 폴백)하며 strict(fail-closed) 모드와 팩 검증 헬퍼를 지원하고, 커널 자체는 SM80+에서 BF16도 검증했습니다. 동적 per-tensor activation scale의 불변성과 large-M/prefill parity는 보장하지 않습니다. 자세한 수치와 한계는 [docs/results.md](docs/results.md)와 아래 Limitations를 참조하세요.

## What problem does this solve?

vLLM ships a beta batch-invariance mode (`VLLM_BATCH_INVARIANT=1`): greedy decoding should give the same tokens for a request whether it runs alone or alongside other requests. For FP8 checkpoints on GPUs without FP8 tensor cores (e.g. Turing SM75, Ampere SM80), the practical fast kernel is **Marlin W8A16** (FP8 weights, FP16/BF16 activations, dequantization fused in-kernel). Upstream, however, classifies Marlin as not batch-invariant, so in batch-invariant mode the FP8 linear layer falls back to dequantizing the weights to BF16 **on every call** and running a plain BF16 linear. That costs extra weight traffic (FP8 read + BF16 write + BF16 read), extra kernels, and still leaves the well-known problem that batch-dependent kernel selection changes per-row results.

BI-Marlin takes the other route: keep Marlin's fused FP8 dequantization, but remove every source of batch-dependence from its schedule. Weights are packed once, and the kernel always uses the same fixed partitioning, the same tile, and the same reduction order for a given row — regardless of the total batch size `M` those rows arrive in.

## Why BI-Marlin?

- **Fixed-config Marlin, vendored.** The fast Marlin W8A16 core is reused; the host-side config selection that upstream derives from the runtime batch size is replaced by a caller-fixed configuration.
- **Virtual-parallel `P0=1` (recommended path).** Instead of launching the kernel once per row chunk, `apply_adaptive_virtual` runs a **single launch**: the kernel internally groups fixed-size row chunks and replays a `prob_m`-independent slice partitioning (`P0=1`). The per-row accumulation order is therefore the same for every `M`.
- **Atomics off, FP32 reduction.** Atomic split-K accumulation is disabled, and partial sums are combined with a fixed-order FP32 global reduction. (The `use_fp32_reduce=False` path is bound to atomics and deadlocks when atomics are forced off — see [docs/design.md](docs/design.md).)
- **Fixed-size row chunking (`fb2`/`fb4`).** The chunked paths split rows into fixed-size chunks (32 or 64 rows) so every launch stays in Marlin's `parallel=1` regime. `fb2` and `fb4` use the identical thread tile (`thread_k=64`, `thread_n=256`) and are verified **bitwise equal** (`torch.equal`) across shapes and `M`, which is what makes the adaptive `fb2`/`fb4` switch safe.
- **Pack once, not per call.** `prepare_fp8_marlin` does the Marlin repacking and scale permutation a single time at load; inference calls then read FP8 weights directly, with no per-call BF16 materialization.

### Architecture

```mermaid
flowchart TD
    L["vLLM Fp8LinearMethod layers"]
    P["patch_vllm_fp8_linear<br/>capture weights before upstream repack"]
    PREP["prepare_fp8_marlin<br/>pack FP8 weights and scales once"]
    PACKED["PackedFP8"]
    APP["apply_adaptive_virtual<br/>single kernel launch"]
    KERN["Fixed-config Marlin virtual parallel P0=1<br/>atomics off, FP32 reduction"]
    OUT["Output rows bitwise independent<br/>of M, position and filler"]
    FB["Stock vLLM path<br/>fallback"]
    L --> P
    P -->|"process_weights_after_loading"| PREP
    PREP --> PACKED
    PACKED --> APP
    APP --> KERN
    KERN --> OUT
    P -.->|"pack fails"| FB
    APP -.->|"no packed weights or activation dtype mismatch"| FB
```

The same diagram is available as a source file at [assets/diagrams/architecture.mmd](assets/diagrams/architecture.mmd). The needle-test and virtual-parallel diagrams are in [assets/diagrams/invariance-needle.mmd](assets/diagrams/invariance-needle.mmd) and [assets/diagrams/virtual-parallel.mmd](assets/diagrams/virtual-parallel.mmd).

## Quickstart

```bash
# Recommended when PyTorch (CUDA build) is already installed: builds the
# CUDA extension at install time (standard for CUDA-extension packages).
pip install --no-build-isolation -e .

# Plain `pip install -e .` also works: it installs the Python package and
# the extension is JIT-compiled on first use instead (see below).
```

```python
import torch
from bi_marlin import prepare_fp8_marlin, apply_adaptive_virtual

# w_fp8: (N, K) float8_e4m3fn on CUDA; w_scale: scalar or (N,)
packed = prepare_fp8_marlin(w_fp8, w_scale, group_size=-1)  # pack once
y = apply_adaptive_virtual(x_fp16, packed)  # (M, K) -> (M, N), bitwise batch-invariant
```

The first call JIT-compiles the CUDA extension (an `nvcc` toolchain is required), so allow extra time on first use. See [docs/api.md](docs/api.md) for the full API.

## vLLM integration

The environment variables must be set **before** importing vLLM, and the patch must be applied before the model is loaded:

```python
import os

os.environ["VLLM_BATCH_INVARIANT"] = "1"
os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"  # in-process workers: patch applies

from bi_marlin.vllm_integration import patch_vllm_fp8_linear

patch_vllm_fp8_linear()  # packs each FP8 linear layer at load time

from vllm import LLM, SamplingParams

llm = LLM(model="Qwen/Qwen3-0.6B-FP8", dtype="float16", enforce_eager=True)
out = llm.generate(["The capital of France is"], SamplingParams(temperature=0, max_tokens=32))
```

`patch_vllm_fp8_linear()` complements upstream `VLLM_BATCH_INVARIANT=1` — it replaces only the FP8 linear path; determinism of attention, norms, and collectives remains upstream's job. Full step-by-step instructions, fallback behavior, and troubleshooting are in [docs/vllm-integration.md](docs/vllm-integration.md).

## Requirements

| Requirement | Minimum / notes |
|---|---|
| Python | >= 3.10 |
| PyTorch | 2.x with CUDA |
| CUDA toolchain | `nvcc` available (extension is JIT-built on first use) |
| GPU | SM75+ with FP16 activations; SM80+ additionally for BF16 activations |

## Key results

All numbers below are summarized in [docs/results.md](docs/results.md), including methodology and environment caveats. Highlights:

| Result | Outcome |
|---|---|
| Batch invariance (needle test) | **ALL PASS** — needle row bitwise identical alone / at front / at back with 100x filler, swept over `M` and shapes; `fb2 == fb4` bitwise |
| T4 (SM75, FP16) chunked adaptive parity vs auto Marlin | `M <= 128`: **>= 0.99** (mostly 1.0–1.4x) |
| T4 virtual-parallel (`P0=1`) parity | `M=256`: 0.97–1.01x; `M=512`: 0.90–0.94x |
| A100-PCIE-40GB (SM80) | BF16 tests **ALL PASS**, FP16 regression **ALL PASS**; exp15 parity `M=1–64`: 0.94–1.42x, `M=256`: 0.53–0.90x, `M=512`: 0.49–0.79x |
| End-to-end vLLM (Qwen3-0.6B-FP8, vLLM 0.35.0) | 112/112 FP8 layers patched; greedy tokens/logprobs bitwise identical alone vs batched; tokens 32/32 match stock; batch-16 decode **934.9 vs 780.1 tok/s (1.20x)** vs stock BI-off in the measured setup |

## Limitations / honest scope

- **The vLLM patch packs per-layer for an auto-detected activation dtype** (explicit `act_dtype` > vLLM model-config dtype > layer bias dtype > torch default > FP16); activations whose dtype differs from the packed dtype fall back to the stock path (or raise with `strict=True`). The kernel supports BF16 activations on SM80+ (validated on a real A100), but the measured end-to-end setup was FP16.
- **Dynamic per-tensor activation scale is NOT batch-invariant**, by construction: the scale depends on the whole batch (amax), so no GEMM fix can make the layer invariant. This is an activation-scheme property, not a kernel bug. (A static per-tensor *weight* scale is fine and supported.)
- **Large-M parity is not at 1.0x.** T4: `M=256` 0.94–1.01x, `M=512` ~0.89–0.94x. A100: `M=256` 0.53–0.90x, `M=512` 0.49–0.79x. The gap grows with `M` because auto Marlin's `M`-dependent K-partitioning schedule is better at large `M`; this cost is inherent to fixing the schedule.
- **Prefill parity is out of scope.** The project targets the decode regime; prefill invariance is tested, but no prefill speed parity is claimed.
- **The invariance contract is narrow.** Same packed weights + same function ⇒ row output bitwise independent of `M`/position/filler for covered configs. It is **not** a guarantee across different packed instances, devices, or versions.

## Repository structure

```
.
├── README.md
├── docs/
│   ├── design.md            # method, partitioning bug, rejected alternatives
│   ├── api.md               # public API reference
│   ├── results.md           # consolidated measurements
│   ├── experiments.md       # experiment index (hypothesis / verdict / evidence)
│   ├── SERVING_READINESS.md # serving-readiness gaps tracked post-v0.1.0
│   ├── vllm-integration.md  # step-by-step vLLM patch guide
│   └── research/            # archived research notes (2026-12-15)
├── assets/diagrams/         # mermaid sources for the figures above
├── bi_marlin/               # package: kernel entry points + vllm_integration
└── results/
    └── README.md            # what is (and is not) shipped under results/
```

The `bi_marlin` package (kernel entry points plus `vllm_integration`), tests, and benchmarks live alongside these docs in the repository tree; see `pyproject.toml` for the packaging layout.

## Documentation

- [Design](docs/design.md) — why the schedule is fixed, the Marlin partitioning problem, and every alternative that was tried and rejected
- [API reference](docs/api.md) — `prepare_fp8_marlin`, `PackedFP8`, the `apply_*` functions, and the exact invariance contract
- [Results](docs/results.md) — consolidated parity/invariance tables and methodology
- [Experiments](docs/experiments.md) — EXP-by-EXP index from the Triton prototype to end-to-end vLLM
- [Serving readiness](docs/SERVING_READINESS.md) — what remains before real serving use (integration form, fail-closed behavior, packaging)
- [vLLM integration](docs/vllm-integration.md) — running the patch in vLLM, fallback behavior, troubleshooting
- [Archived research notes](docs/research/DECISIONS.md) — the original decision log and companion documents, copied for provenance

## Contributing

Issues and pull requests are welcome. If you change anything that touches accumulation order, partitioning, or config selection, please include needle-test evidence (bitwise equality across `M`, positions, and filler) rather than only error metrics — a smaller error is not evidence of invariance. Keep performance claims tied to a stated methodology (same-session interleaved measurement, medians, environment), following [docs/results.md](docs/results.md).

## License & citation

Licensed under the Apache-2.0 license; see the `LICENSE` file in the repository root.

The Marlin kernel lineage vendored here originates from vLLM's Marlin implementation (Apache-2.0); see the acknowledgment in the license/notices shipped with the code.

For citation, please cite this repository and the release version you used (v0.1.0) once the corresponding release is published.
