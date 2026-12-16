# API reference (`bi_marlin` v0.1.0)

```python
from bi_marlin import (
    prepare_fp8_marlin,
    PackedFP8,
    apply_adaptive_virtual,   # recommended
    apply_adaptive,
    apply_virtual,
    apply_chunked_cpp,
)
from bi_marlin.vllm_integration import patch_vllm_fp8_linear, unpatch_vllm_fp8_linear, BI_PACKED_COUNT
```

## Invariance contract

> Same packed weights + same function ⇒ row output bitwise independent of `M`/position/filler, for covered configurations. This is **not** a guarantee across different packed instances, devices, or versions.

Unpacked, the contract is:

- You call the **same** entry point on the **same** `PackedFP8` object.
- The configuration must be one covered by the tests (fixed-config Marlin, atomics off, FP32 reduction; `fb2`/`fb4` adaptive switching included because the two are proven bitwise-equal — see [design.md](design.md)).
- Then, for any row, its output is bitwise identical no matter the total batch size `M`, the row's position, or the other rows present.
- Re-packing the same logical weights into a *new* `PackedFP8`, moving to a different GPU, or upgrading the package creates a new situation: outputs may differ in the last bits, and cross-instance bitwise equality is explicitly **not** promised.
- The contract also does not cover activation schemes whose scale is computed from the whole batch (dynamic per-tensor activation scaling) — such a layer cannot be invariant regardless of the GEMM (see Limitations in the [README](../README.md)).

## `prepare_fp8_marlin(w_fp8, w_scale, bias=None, group_size=-1, act_dtype=torch.float16)`

Packs FP8 `(N, K)` weights and their scales into Marlin layout. This is a one-time, load-time cost; the returned `PackedFP8` can then serve any batch size.

| Parameter | Type / shape | Notes |
|---|---|---|
| `w_fp8` | `(N, K)`, `torch.float8_e4m3fn`, CUDA | Weight matrix, output-major `(N, K)`. FP8 (1 byte/param) is preserved — no BF16 materialization. |
| `w_scale` | scalar / 1-element, `(N,)`, or `(K/group_size, N)` | Shape depends on `group_size` (below). A static per-tensor weight scale (scalar) is expanded to per-channel internally. |
| `bias` | `(N,)` tensor or `None` | Optional; packed (and permuted) if given. Padding to the padded `N` is handled internally. |
| `group_size` | `-1` (default) or `128` | `-1`: per-output-channel scales — pass a scalar/1-element or `(N,)` scale. `128`: group scales — pass `(K/128, N)`. These are the supported modes. |
| `act_dtype` | `torch.float16` (default) or `torch.bfloat16` | Activation dtype the packed weights are built for. `float16` works on SM75+; `bfloat16` requires an SM80+ build (see SM gating below). |

Returns a `PackedFP8`. Weight padding to Marlin-compatible `(padded_n, padded_k)` (multiples of 256×128 in the fixed configs) happens inside; callers always see logical `(N, K)` shapes in and `(M, N)` out.

**Group-size note.** With group-128 scales, the adaptive wrappers always dispatch to `fb=2`: the `fb=4`/group instantiation is not emitted for these builds. Per-channel scales (`group_size=-1`) support both `fb=2` and `fb=4`, selected adaptively by the wrappers below.

## `PackedFP8`

Dataclass returned by `prepare_fp8_marlin`. Treat it as opaque — construct it via `prepare_fp8_marlin`, pass it to the `apply_*` functions, and reuse it across calls.

| Field | Meaning |
|---|---|
| `qweight` | Packed/repacked Marlin weight tensor |
| `scales` | Permuted scales in activation dtype (exponent-rebased for the fused dequant path) |
| `bias` | Packed bias, or `None` if no bias was given |
| `size_n`, `size_k` | Logical weight shape `(N, K)` |
| `padded_n`, `padded_k` | Padded shape actually laid out for the kernel |
| `group_size` | `-1` (per-channel/scalar) or `128` (group scales) |
| `act_dtype` | Activation dtype this pack was built for (`float16` default) |
| `_workspace` | Private, lazily allocated lock/workspace buffer; do not touch |

## Apply functions

All take activations `x` of shape `(M, K)` in `packed.act_dtype` on CUDA, and return `(M, N)` in the same dtype. `M` may vary freely between calls — that is the point of the invariance contract.

| Function | Use case | Launch mode |
|---|---|---|
| `apply_adaptive_virtual(x, packed)` | **Recommended default.** Decode and general serving. | **Single launch.** Virtual-parallel `P0=1` partitioning; `fb=2` for `M <= 32` or group-scaled weights, else `fb=4`. |
| `apply_virtual(x, packed, *, fixed_m_blocks=4, virtual_parallel=-1, fresh_workspace=False, use_fp32_reduce=True)` | Single-launch path with explicit control (e.g. forcing `fb`, fresh workspace for diagnostics). | Single launch, virtual-parallel. `virtual_parallel=-1` lets the binding choose `P0` from shape/SM count only (the invariant choice is `P0=1`; `P0>1` is known non-invariant — see [design.md](design.md)). |
| `apply_adaptive(x, packed)` | Chunked alternative to the virtual path; same adaptive policy. | Multiple launches (fixed-size row chunks), chunk loop in C++. `fb=2` for `M <= 32` or group-scaled, else `fb=4`. |
| `apply_chunked_cpp(x, packed, *, fixed_m_blocks=4)` | Chunked path with a fixed chunking config (`fixed_m_blocks*16` rows per chunk). | Multiple launches inside one binding call; fixed-order FP32 reduction, atomics off. |
| `apply_chunked(x, packed, *, fixed_m_blocks=4, use_fp32_reduce=True)` | Lower-level chunked path (Python chunk loop + `cat`). | Multiple launches, one per fixed-size chunk. |
| `apply_chunked_fast(x, packed, *, fixed_m_blocks=4)` | Lower-level chunked path writing into a preallocated output. | Multiple launches; always FP32 reduction. |
| `apply(x, packed, *, fixed_m_blocks=1, use_fp32_reduce=True)` | Lower-level single-launch primitive. Invariant only for a *fixed* `(packed, fixed_m_blocks, use_fp32_reduce)` — a single launch with `prob_m` beyond one block leaves the `parallel=1` regime and breaks invariance at the boundary (measured: `fb=1` at `M>=32`, `fb=4` at `M>=128`). Prefer the wrappers above. | Single launch. |

Notes common to all:

- **`use_fp32_reduce=False` is not a supported option.** That path is coupled to atomic accumulation; forcing atomics off with it deadlocks (measured). The binding rejects the combination — FP32 reduction is mandatory.
- A dtype mismatch between `x` and `packed.act_dtype` raises `ValueError`, as do a `K` mismatch, non-CUDA activations, and (at pack time) wrong scale/bias shapes or non-finite scale/bias values. Validation raises before the CUDA extension is loaded and is not stripped by `python -O`.
- Non-contiguous inputs are made contiguous internally; padded-`K`/`N` handling is internal.

## SM gating (FP16 vs BF16)

| Activation dtype | Requirement |
|---|---|
| `torch.float16` | SM75 (Turing) and newer |
| `torch.bfloat16` | SM80 (Ampere) and newer — BF16 kernel instantiations only exist in SM80+ builds (enabled from `TORCH_CUDA_ARCH_LIST` or the detected device capability), and were execution-validated on a real A100. On an SM75-only build, BF16 packs cannot be used. |

Pack for the dtype you run: `prepare_fp8_marlin(..., act_dtype=...)` must match the activations passed to `apply_*`.

## vLLM integration

```python
from bi_marlin.vllm_integration import (
    patch_vllm_fp8_linear, unpatch_vllm_fp8_linear, verify_bi_packed,
    BI_PACKED_COUNT, BI_SEEN_COUNT,
)

patch_vllm_fp8_linear()             # act_dtype=None (auto) by default; idempotent
patch_vllm_fp8_linear(strict=True)  # fail-closed variant (fresh process/patch)
unpatch_vllm_fp8_linear()           # restore the original upstream methods
n = verify_bi_packed()              # raises unless every seen FP8 layer packed
print(BI_PACKED_COUNT[0], BI_SEEN_COUNT[0])  # packed / seen this patch session
```

`patch_vllm_fp8_linear(act_dtype=None, strict=False)` must be called before the model is loaded. It captures each FP8 layer's weights before upstream repacking, packs them once with `prepare_fp8_marlin`, and routes activations matching the packed dtype through `apply_adaptive_virtual`. With `act_dtype=None` the pack dtype is auto-detected per layer (explicit argument > vLLM model-config dtype recorded on `Fp8LinearMethod.input_dtype` > layer bias dtype > torch default > float16 with a warning); pass `torch.bfloat16` explicitly only on an SM80+ build. By default a layer that fails to pack (or a runtime dtype/bias mismatch) falls back to the stock upstream path with a warning; with `strict=True` pack failures abort model loading and runtime mismatches raise `RuntimeError`. `verify_bi_packed(expected_layers=None)` raises unless the packed count equals the seen count (and the expected total, when given) — call it after load as a startup health check. `BI_PACKED_COUNT`/`BI_SEEN_COUNT` are one-element list counters for the current patch session (reset by each successful patch call). See [vllm-integration.md](vllm-integration.md) for the step-by-step guide and troubleshooting.
