"""Batch-invariant FP8 W8A16 GEMM based on a fixed-config Marlin kernel.

The practical FP8 kernel on GPUs without FP8 tensor cores (SM75/SM80) is
Marlin, but upstream Marlin picks its threadblock config from the runtime
batch size M, which changes the per-row accumulation order at M=16/17 and
breaks batch invariance. This package vendors the Marlin kernel with the
host-side config selection replaced by a caller-fixed config
(`fixed_m_blocks`), atomics disabled, and everything else (dequant MMA
pipeline, repacking, scale permutation) unchanged.

Scope: FP16 activations (SM75+) and BF16 activations (SM80+ builds only,
``BI_HAS_BF16``), E4M3fn weights, scalar / per-output-channel scales
(``group_size=-1``) or group-128 scales (``group_size=128``), optional
bias, FP32 global reduction. Preferred entry point is
``apply_adaptive_virtual``. ``use_fp32_reduce=False`` is rejected by the
binding: that path is coupled to atomics, which are disabled here.

Note on BF16 validation: the research archive's original docstring said
SM80 execution validation was pending; that is outdated. BF16 on A100
(SM80) passed accuracy, fb2==fb4, and needle-invariance tests on
2026-12-16 (see results/RESULTS_FINAL.md in the research archive).

Limitations:
- Large-M parity gap: at large M (512+) this fixed-config kernel trails
  upstream auto-Marlin, whose M-dependent split-K scheduling it must not
  reproduce (measured ~0.9x on T4 at M=512, lower on A100).
- A per-tensor *dynamic* activation scale (batch-wide amax) is NOT
  batch-invariant by construction; this kernel only fixes the GEMM.
  Static weight scales are assumed (prepared once by
  ``prepare_fp8_marlin``).
"""
import math
from dataclasses import dataclass
from pathlib import Path

import torch
import torch.nn.functional as F

__all__ = [
    "PackedFP8",
    "apply",
    "apply_adaptive",
    "apply_adaptive_virtual",
    "apply_chunked",
    "apply_chunked_cpp",
    "apply_chunked_fast",
    "apply_virtual",
    "prepare_fp8_marlin",
]

_EXT = None


def _load_ext():
    global _EXT
    if _EXT is not None:
        return _EXT
    # Prefer the extension built by setup.py at install time (no nvcc
    # needed at runtime); fall back to JIT-compiling from the packaged
    # csrc/ sources below.
    try:
        from . import bi_marlin_ext

        _EXT = bi_marlin_ext
        return _EXT
    except ImportError:
        pass
    import importlib

    for _mod_name in ("bi_marlin_ext", "bi_marlin._ext"):
        try:
            _EXT = importlib.import_module(_mod_name)
            return _EXT
        except ImportError:
            continue
    from torch.utils.cpp_extension import load

    csrc = Path(__file__).resolve().parent / "csrc"
    sources = [
        str(csrc / "marlin" / "marlin.cu"),
        str(csrc / "marlin" / "gptq_marlin_repack.cu"),
        str(csrc / "bi_marlin_binding.cu"),
    ]
    # BF16 kernel instantiations exist only for SM80+; enable them when the
    # target arch (env override or device) is >= 8.0.
    import os

    arch_env = os.environ.get("TORCH_CUDA_ARCH_LIST", "")
    has_bf16 = False
    if arch_env:
        for tok in arch_env.replace("+PTX", "").split(";"):
            digits = tok.strip().replace(".", "")
            if digits.isdigit() and int(digits) >= 80:
                has_bf16 = True
    elif torch.cuda.is_available():
        has_bf16 = torch.cuda.get_device_capability()[0] >= 8
    cuda_flags = ["-O3", "-std=c++20"] + (["-DBI_HAS_BF16"] if has_bf16 else [])
    c_flags = ["-O3", "-std=c++20"] + (["-DBI_HAS_BF16"] if has_bf16 else [])
    _EXT = load(
        name="bi_marlin_ext",
        sources=sources,
        extra_include_paths=[str(csrc), str(csrc / "marlin")],
        extra_cuda_cflags=cuda_flags,
        extra_cflags=c_flags,
        verbose=False,
    )
    return _EXT


def _check_activation(a, packed):
    """Validate activations against a packed weight.

    Raises TypeError/ValueError (never assert) so the checks also hold
    under `python -O`. Runs before the extension is loaded, so misuse is
    reported without needing a CUDA build.
    """
    if not torch.is_tensor(a):
        raise TypeError(f"activations must be a torch.Tensor, got {type(a).__name__}")
    if a.dim() != 2:
        raise ValueError(f"activations must be 2D (M, K), got shape {tuple(a.shape)}")
    if a.dtype != packed.act_dtype:
        raise ValueError(
            f"activation dtype {a.dtype} != packed act_dtype {packed.act_dtype}; "
            "repack with prepare_fp8_marlin(..., act_dtype=...) matching the activations"
        )
    if a.shape[1] != packed.size_k:
        raise ValueError(
            f"activation K={a.shape[1]} != packed weight K={packed.size_k}"
        )
    if not a.is_cuda:
        raise ValueError("activations must be on a CUDA device")


def _workspace_for(packed, device):
    """Return the per-packed lock/workspace buffer for `device`.

    Reallocates when the packed weights are first used on a different
    device than the one the existing buffer was allocated on.
    """
    ws = packed._workspace
    if ws is None or ws.device != device:
        sms = torch.cuda.get_device_properties(device).multi_processor_count
        # Locks are indexed per in-flight tile slice; over-allocate generously.
        ws = torch.zeros(sms * 64, dtype=torch.int32, device=device)
        packed._workspace = ws
    return ws


def _check_finite(name, t):
    """Load-time sanity: scales/bias with NaN/Inf would silently poison every row."""
    if t is None:
        return
    if not bool(torch.isfinite(t.float()).all()):
        raise ValueError(f"{name} contains non-finite values")


def _round_up(x, y):
    return ((x + y - 1) // y) * y


def _scale_perms():
    scale_perm = []
    for i in range(8):
        scale_perm.extend([i + 8 * j for j in range(8)])
    scale_perm_single = []
    for i in range(4):
        scale_perm_single.extend([2 * i + j for j in [0, 1, 8, 9, 16, 17, 24, 25]])
    return scale_perm, scale_perm_single


def _marlin_padded_nk(size_n, size_k, group_size=-1):
    group = group_size if group_size > 0 else 1
    candidates = (
        (_round_up(size_n, 64), _round_up(size_k, math.lcm(128, group))),
        (_round_up(size_n, 128), _round_up(size_k, math.lcm(64, group))),
    )
    padded_n, padded_k = min(candidates, key=lambda nk: (nk[0] * nk[1], nk[0] + nk[1]))
    # BI-MARLIN: our fixed configs include thread_n=256 (fb=2/4), so pad N
    # to a multiple of 256 (and K to 128) regardless of the cheaper family.
    return _round_up(padded_n, 256), _round_up(padded_k, 128)


def _marlin_pad_qweight(qweight, size_n, size_k, padded_n, padded_k):
    if (padded_n, padded_k) == (size_n, size_k):
        return qweight
    pack_factor = size_k // qweight.size(0)
    return F.pad(qweight, (0, padded_n - size_n, 0, (padded_k - size_k) // pack_factor))


def _marlin_pad_scales(scales, size_n, size_k, padded_n, padded_k, group_size):
    if (padded_n, padded_k) == (size_n, size_k):
        return scales
    pad_rows = padded_k // group_size - scales.size(0) if group_size > 0 else 0
    assert pad_rows >= 0
    return F.pad(scales, (0, padded_n - size_n, 0, pad_rows))


def _marlin_permute_scales(s, size_k, size_n, group_size):
    scale_perm, scale_perm_single = _scale_perms()
    if 0 < group_size < size_k:
        s = s.reshape((-1, len(scale_perm)))[:, scale_perm]
    else:
        s = s.reshape((-1, len(scale_perm_single)))[:, scale_perm_single]
    return s.reshape((-1, size_n)).contiguous()


def _marlin_permute_bias(s):
    origin_shape = s.shape
    _, scale_perm_single = _scale_perms()
    s = s.reshape((-1, len(scale_perm_single)))[:, scale_perm_single]
    return s.reshape(*origin_shape).contiguous()


def _fp8_fused_exponent_bias_scales(scales, act_dtype):
    # Fold the E4M3->act exponent rebasing into the scales (as upstream):
    # FP16 bias diff 2^(5-1)-2^(4-1)=8 -> x256; BF16 diff 120 -> x2^120.
    factor = 256.0 if act_dtype == torch.float16 else float(2**120)
    return (scales.float() * factor).to(act_dtype)


@dataclass
class PackedFP8:
    qweight: torch.Tensor
    scales: torch.Tensor
    bias: torch.Tensor | None
    size_n: int
    size_k: int
    padded_n: int
    padded_k: int
    group_size: int
    act_dtype: torch.dtype = torch.float16
    _workspace: torch.Tensor | None = None


def prepare_fp8_marlin(
    w_fp8: torch.Tensor,
    w_scale: torch.Tensor,
    bias: torch.Tensor | None = None,
    group_size: int = -1,
    act_dtype: torch.dtype = torch.float16,
) -> PackedFP8:
    """Pack (N,K) E4M3fn weights + scales into Marlin layout (one-time cost).

    w_scale: scalar/1-elem, (N,) per-channel (group_size=-1), or
    (K/group_size, N) group scales (group_size=128).
    Returns a PackedFP8 usable with `apply` for any batch size.
    """
    if not torch.is_tensor(w_fp8):
        raise TypeError(f"w_fp8 must be a torch.Tensor, got {type(w_fp8).__name__}")
    if w_fp8.dim() != 2:
        raise ValueError(f"w_fp8 must be 2D (N, K), got shape {tuple(w_fp8.shape)}")
    if w_fp8.dtype != torch.float8_e4m3fn:
        raise ValueError(f"w_fp8 must be float8_e4m3fn, got {w_fp8.dtype}")
    if act_dtype not in (torch.float16, torch.bfloat16):
        raise ValueError(f"act_dtype must be float16 or bfloat16, got {act_dtype}")
    if group_size not in (-1, 128):
        raise ValueError(f"group_size must be -1 or 128, got {group_size}")
    if not torch.is_tensor(w_scale):
        raise TypeError(f"w_scale must be a torch.Tensor, got {type(w_scale).__name__}")
    N, K = w_fp8.shape
    if group_size == 128:
        if K % 128 != 0:
            raise ValueError(f"group_size=128 requires K divisible by 128, got K={K}")
        if w_scale.numel() != (K // 128) * N:
            raise ValueError(
                f"group_size=128 w_scale must have (K/128)*N={(K // 128) * N} "
                f"elements, got shape {tuple(w_scale.shape)}"
            )
    elif w_scale.numel() not in (1, N):
        raise ValueError(
            f"group_size=-1 w_scale must be scalar or have N={N} elements, "
            f"got shape {tuple(w_scale.shape)}"
        )
    if bias is not None:
        if not torch.is_tensor(bias):
            raise TypeError(
                f"bias must be a torch.Tensor or None, got {type(bias).__name__}"
            )
        if bias.numel() != N:
            raise ValueError(
                f"bias must have N={N} elements, got shape {tuple(bias.shape)}"
            )
    _check_finite("w_scale", w_scale)
    _check_finite("bias", bias)
    if not w_fp8.is_cuda:
        raise ValueError("w_fp8 must be on a CUDA device")
    ext = _load_ext()
    padded_n, padded_k = _marlin_padded_nk(N, K, group_size)

    # Pack FP8 (N,K) -> int32 (N,K/4) -> transpose (K/4,N) -> pad -> repack.
    qweight = w_fp8.contiguous().view(torch.int32).T.contiguous()
    qweight = _marlin_pad_qweight(qweight, N, K, padded_n, padded_k)
    qweight = ext.gptq_marlin_repack(qweight, padded_k, padded_n, 8)

    if group_size == -1:
        if w_scale.numel() == 1:
            scales = w_scale.reshape(1, 1).repeat_interleave(N, 1)
        else:
            scales = w_scale.reshape(1, N)
    else:
        scales = w_scale.reshape(K // group_size, N)
    scales = scales.to(act_dtype)
    scales = _marlin_pad_scales(scales, N, K, padded_n, padded_k, group_size)
    scales = _marlin_permute_scales(scales, padded_k, padded_n, group_size)
    scales = _fp8_fused_exponent_bias_scales(scales, act_dtype).contiguous()

    packed_bias = None
    if bias is not None:
        b = bias.to(act_dtype)
        if padded_n != N:
            b = F.pad(b, (0, padded_n - N))
        packed_bias = _marlin_permute_bias(b.contiguous())

    return PackedFP8(qweight=qweight, scales=scales, bias=packed_bias,
                     size_n=N, size_k=K, padded_n=padded_n, padded_k=padded_k,
                     group_size=group_size, act_dtype=act_dtype)


def apply(
    a: torch.Tensor,
    packed: PackedFP8,
    *,
    fixed_m_blocks: int = 1,
    use_fp32_reduce: bool = True,
) -> torch.Tensor:
    """Y = A @ W^T for A (M,K) fp16, any M. Bitwise invariant to M and to
    row position for a fixed (packed, fixed_m_blocks, use_fp32_reduce)."""
    _check_activation(a, packed)
    ext = _load_ext()
    M, K = a.shape
    a = a.contiguous()
    if packed.padded_k != K:
        a = F.pad(a, (0, packed.padded_k - K))
    ws = _workspace_for(packed, a.device)
    out = ext.marlin_gemm(
        a, packed.qweight, packed.bias, packed.scales, ws,
        M, packed.padded_n, packed.padded_k, use_fp32_reduce, fixed_m_blocks,
    )
    if packed.padded_n != packed.size_n:
        out = out[:, : packed.size_n].contiguous()
    return out


def apply_chunked(
    a: torch.Tensor,
    packed: PackedFP8,
    *,
    fixed_m_blocks: int = 4,
    use_fp32_reduce: bool = True,
) -> torch.Tensor:
    """`apply` with rows split into fixed-size chunks of
    `fixed_m_blocks*16` rows (last chunk may be partial).

    Why: the Marlin template partitions K among blocks based on
    `parallel = prob_m / m_block_size`. For prob_m <= m_block_size this is
    always 1, and the K-partitioning (hence every row's accumulation
    order) is independent of the exact prob_m. Single-launch calls with
    prob_m beyond one block change the partitioning and break invariance
    at the boundary (measured: fb=1 breaks at M>=32, fb=4 at M>=128).
    Chunked launches keep every launch in the parallel=1 regime for any
    total M, at the cost of reloading weights per chunk.
    """
    _check_activation(a, packed)
    chunk = fixed_m_blocks * 16
    M = a.shape[0]
    if M <= chunk:
        return apply(a, packed, fixed_m_blocks=fixed_m_blocks,
                     use_fp32_reduce=use_fp32_reduce)
    parts = [
        apply(a[i:i + chunk], packed, fixed_m_blocks=fixed_m_blocks,
              use_fp32_reduce=use_fp32_reduce)
        for i in range(0, M, chunk)
    ]
    return torch.cat(parts, dim=0)


def apply_chunked_fast(
    a: torch.Tensor,
    packed: PackedFP8,
    *,
    fixed_m_blocks: int = 4,
) -> torch.Tensor:
    """`apply_chunked` without per-chunk allocation/cat overhead: writes
    each chunk directly into a preallocated (padded) output buffer.
    Always uses FP32 reduction (see binding guard)."""
    _check_activation(a, packed)
    ext = _load_ext()
    M, K = a.shape
    a = a.contiguous()
    if packed.padded_k != K:
        a = F.pad(a, (0, packed.padded_k - K))
    ws = _workspace_for(packed, a.device)
    out = torch.empty((M, packed.padded_n), device=a.device, dtype=a.dtype)
    chunk = fixed_m_blocks * 16
    for i in range(0, M, chunk):
        rows = min(chunk, M - i)
        ext.marlin_gemm_out(
            a[i:i + rows], packed.qweight, packed.bias, packed.scales, ws,
            out[i:i + rows], rows, packed.padded_n, packed.padded_k,
            True, fixed_m_blocks,
        )
    if packed.padded_n != packed.size_n:
        out = out[:, : packed.size_n].contiguous()
    return out


def apply_chunked_cpp(
    a: torch.Tensor,
    packed: PackedFP8,
    *,
    fixed_m_blocks: int = 4,
) -> torch.Tensor:
    """`apply_chunked_fast` with the chunk loop inside the C++ binding
    (single pybind call, no per-chunk Python or cat overhead)."""
    _check_activation(a, packed)
    ext = _load_ext()
    M, K = a.shape
    a = a.contiguous()
    if packed.padded_k != K:
        a = F.pad(a, (0, packed.padded_k - K))
    ws = _workspace_for(packed, a.device)
    out = torch.empty((M, packed.padded_n), device=a.device, dtype=a.dtype)
    ext.marlin_gemm_chunked(
        a, packed.qweight, packed.bias, packed.scales, ws,
        out, M, packed.padded_n, packed.padded_k,
        fixed_m_blocks * 16, fixed_m_blocks,
    )
    if packed.padded_n != packed.size_n:
        out = out[:, : packed.size_n].contiguous()
    return out


def apply_virtual(
    a: torch.Tensor,
    packed: PackedFP8,
    *,
    fixed_m_blocks: int = 4,
    virtual_parallel: int = -1,
    fresh_workspace: bool = False,
    use_fp32_reduce: bool = True,
) -> torch.Tensor:
    """Single-launch virtual-parallel path: the kernel internally groups
    row-chunks and replays a prob_m-independent slice partitioning
    (P0 chosen in the binding from shape/SM count only)."""
    _check_activation(a, packed)
    ext = _load_ext()
    M, K = a.shape
    a = a.contiguous()
    if packed.padded_k != K:
        a = F.pad(a, (0, packed.padded_k - K))
    if fresh_workspace:
        sms = torch.cuda.get_device_properties(a.device).multi_processor_count
        ws = torch.zeros(sms * 64, dtype=torch.int32, device=a.device)
    else:
        ws = _workspace_for(packed, a.device)
    out = torch.empty((M, packed.padded_n), device=a.device, dtype=a.dtype)
    ext.marlin_gemm_virtual(
        a, packed.qweight, packed.bias, packed.scales, ws,
        out, M, packed.padded_n, packed.padded_k, fixed_m_blocks,
        virtual_parallel, use_fp32_reduce,
    )
    if packed.padded_n != packed.size_n:
        out = out[:, : packed.size_n].contiguous()
    return out


def apply_adaptive_virtual(a: torch.Tensor, packed: PackedFP8) -> torch.Tensor:
    _check_activation(a, packed)
    fb = 2 if (a.shape[0] <= 32 or packed.group_size > 0) else 4
    return apply_virtual(a, packed, fixed_m_blocks=fb)


def apply_adaptive(a: torch.Tensor, packed: PackedFP8) -> torch.Tensor:
    """Dispatch by M between the fb=2 (chunk32) and fb=4 (chunk64) configs.

    Safe iff both configs produce bitwise-identical outputs for every row.
    They share the same threadblock tile (thread_k=64, thread_n=256,
    256 threads) and the same parallel=1 launch regime; only the host-side
    row chunking differs. Verified bitwise-equal in tests across shapes
    and M (see results/). If that equivalence ever breaks (e.g. kernel
    config changes), this wrapper must not be used.
    """
    # group-128 scales: only the fb=1/fb=2 template instantiations exist
    # (fb=4/group8 is not emitted by nvcc for sm75 -- see kernel_selector.h),
    # so group-scaled weights always use fb=2.
    _check_activation(a, packed)
    fb = 2 if (a.shape[0] <= 32 or packed.group_size > 0) else 4
    return apply_chunked_cpp(a, packed, fixed_m_blocks=fb)
