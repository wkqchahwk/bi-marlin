"""Optional vLLM integration: route FP8 linear layers through BI-Marlin.

This module monkey-patches ``Fp8LinearMethod`` so packed FP8 weights are
repacked once at load time (``prepare_fp8_marlin``) and subsequent calls
run the batch-invariant kernel (``apply_adaptive_virtual``) instead of
the stock Marlin path.

Failure policy (default is fail-soft, per layer):

- If packing a layer fails, that layer keeps ``_bi_packed = None`` and
  the stock path is used; a warning is logged. Nothing fails at startup
  unless you ask for it to.
- ``patch_vllm_fp8_linear(strict=True)`` makes packing fail-closed: a
  pack failure aborts model loading, and a runtime activation-dtype or
  bias mismatch raises instead of silently falling back.
- Either way, call :func:`verify_bi_packed` after loading to assert
  every FP8 layer the patched loader saw was actually packed.

Activation dtype: ``act_dtype=None`` (the default) auto-detects per
layer, in this precedence order: the ``Fp8LinearMethod.input_dtype``
recorded from vLLM's model config (vLLM 0.35.0), then the layer bias
dtype, then torch's default dtype, then float16 (with a warning).
Pass an explicit ``torch.float16``/``torch.bfloat16`` to override.
BF16 packing requires an SM80+ build.

Requirements / setup (handled by the *caller*, not this module):

- Set ``VLLM_BATCH_INVARIANT=1`` in the environment *before* importing
  vLLM, so upstream vLLM enables its own batch-invariant ops. Neither
  importing this module nor calling :func:`patch_vllm_fp8_linear` sets
  any environment variable as a side effect; in your entry point, before
  importing vllm::

      import os
      os.environ["VLLM_BATCH_INVARIANT"] = "1"

- Set ``VLLM_ENABLE_V1_MULTIPROCESSING=0`` (also before importing vLLM)
  so vLLM workers run in-process and the monkey-patch applies::

      os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"

Block-quantized checkpoints with 128x128 weight scales are supported
(packed as group-128 scales, layout resolved from vLLM's block-size
metadata -- see :func:`_expand_block_scales`); per-tensor scaled
weights are supported with ``group_size=-1``.

Tested end-to-end against vLLM 0.35.0 (see docs/vllm-integration.md).
``vllm`` is imported lazily inside :func:`patch_vllm_fp8_linear`, so
importing this module does not require vLLM (or a GPU).
"""

import logging

import torch

from ._core import apply_adaptive_virtual, prepare_fp8_marlin

__all__ = [
    "BI_PACKED_COUNT",
    "BI_SEEN_COUNT",
    "patch_vllm_fp8_linear",
    "unpatch_vllm_fp8_linear",
    "verify_bi_packed",
]

logger = logging.getLogger(__name__)

# One-element counters (mutated in place) for the current patch session:
# FP8 layers seen by the patched loader, and layers successfully packed.
# Reset by each successful patch_vllm_fp8_linear() call.
BI_SEEN_COUNT = [0]
BI_PACKED_COUNT = [0]

# (process_weights_after_loading, apply) of the unpatched class, or None.
_ORIGINALS = None
# (act_dtype, strict) of the active patch, or None.
_PATCH_OPTS = None

_SUPPORTED_ACT_DTYPES = (torch.float16, torch.bfloat16)


def _resolve_act_dtype(act_dtype, method, bias):
    """Pick the activation dtype to pack for one layer.

    Precedence: explicit `act_dtype` argument > the method's recorded
    model dtype (`Fp8LinearMethod.input_dtype`, taken from vLLM's model
    config on v0.35.0) > layer bias dtype > torch's default dtype >
    float16 (with a warning).
    """
    if act_dtype is not None:
        return act_dtype
    method_dtype = getattr(method, "input_dtype", None)
    bias_dtype = None if bias is None else bias.dtype
    default_dtype = torch.get_default_dtype()
    for dtype in (method_dtype, bias_dtype, default_dtype):
        if dtype in _SUPPORTED_ACT_DTYPES:
            return dtype
    logger.warning(
        "bi-marlin: could not auto-detect activation dtype "
        "(model config=%r, bias=%r, torch default=%r); packing for "
        "float16. Pass act_dtype= to patch_vllm_fp8_linear() to override",
        method_dtype,
        bias_dtype,
        default_dtype,
    )
    return torch.float16


def _method_block_size(method, layer):
    """weight_block_size from method/layer/quant-config metadata, or None."""
    for obj in (method, layer, getattr(method, "quant_config", None)):
        bs = getattr(obj, "weight_block_size", None)
        if bs is not None:
            return tuple(bs)
    return None


def _expand_block_scales(s0, size_n, size_k, block_size):
    """Expand vLLM block-quant scales to bi-marlin group-128 layout.

    Input layout is vLLM's canonical parameter layout, shape
    ``(ceil(N/block_n), ceil(K/block_k))`` -- this is what v0.35.0
    allocates for ``weight_scale_inv`` (BlockQuantScaleParameter) and
    what upstream Marlin prep consumes (transpose, then expand along N).
    Output is ``(K/block_k, N)``, the layout ``prepare_fp8_marlin``
    expects for ``group_size=128``.

    The transposed layout ``(K-blocks, N-blocks)`` is accepted only when
    the shape is unambiguous (non-square block grid). For square block
    grids the canonical layout always wins: shape alone cannot tell the
    two apart, and guessing wrong silently mis-scales every output
    channel of the layer while invariance tests still pass.
    """
    block_n, block_k = block_size
    if (block_n, block_k) != (128, 128):
        raise ValueError(
            f"unsupported weight_block_size {block_size}: bi-marlin block "
            "packing requires 128x128 block scales"
        )
    canonical = (
        (size_n + block_n - 1) // block_n,
        (size_k + block_k - 1) // block_k,
    )
    shape = tuple(s0.shape)
    if shape == canonical:
        return s0.float().repeat_interleave(block_n, dim=0)[:size_n].T.contiguous()
    if shape == (canonical[1], canonical[0]):
        logger.warning(
            "bi-marlin: block scales have transposed (K-blocks, N-blocks) "
            "shape %s for (N, K)=(%s, %s); expanding as transposed layout. "
            "vLLM 0.35.0 allocates (N-blocks, K-blocks) -- check your "
            "checkpoint/loader convention",
            shape,
            size_n,
            size_k,
        )
        return s0.float().repeat_interleave(block_n, dim=1)[:, :size_n].contiguous()
    raise ValueError(
        f"unexpected weight_scale_inv shape {shape} for (N, K)=({size_n}, "
        f"{size_k}) with block_size {block_size}: expected canonical "
        f"{canonical} (vLLM parameter layout) or transposed "
        f"{(canonical[1], canonical[0])}"
    )


def _warn_once(layer, attr, msg, *args):
    if not getattr(layer, attr, False):
        setattr(layer, attr, True)
        logger.warning(msg, *args)


def patch_vllm_fp8_linear(act_dtype=None, *, strict=False):
    """Monkey-patch ``Fp8LinearMethod`` to use BI-Marlin for FP8 linears.

    Call before creating the vLLM engine / loading the model. Idempotent:
    calling it again while already patched is a no-op (a warning is
    logged if the options differ). Use :func:`unpatch_vllm_fp8_linear`
    to restore the stock methods.

    Args:
        act_dtype: Activation dtype to pack for, or None (default) to
            auto-detect per layer (see module docstring).
        strict: Fail-closed mode. A pack failure aborts model loading
            instead of falling back to the stock path for that layer,
            and a runtime activation-dtype/bias mismatch raises
            RuntimeError instead of falling back.
    """
    global _ORIGINALS, _PATCH_OPTS
    if act_dtype is not None and act_dtype not in _SUPPORTED_ACT_DTYPES:
        raise ValueError(
            f"act_dtype must be float16, bfloat16, or None (auto), got {act_dtype}"
        )
    if _ORIGINALS is not None:
        if _PATCH_OPTS != (act_dtype, strict):
            logger.warning(
                "bi-marlin: Fp8LinearMethod is already patched with "
                "act_dtype=%r, strict=%r; ignoring new options "
                "act_dtype=%r, strict=%r (unpatch first to change them)",
                _PATCH_OPTS[0],
                _PATCH_OPTS[1],
                act_dtype,
                strict,
            )
        return
    from vllm.model_executor.layers.quantization.fp8 import Fp8LinearMethod

    orig_process = Fp8LinearMethod.process_weights_after_loading
    orig_apply = Fp8LinearMethod.apply

    def patched_process(self, layer):
        BI_SEEN_COUNT[0] += 1
        prefix = getattr(layer, "prefix", "?")
        # Capture original FP8 weights/scales BEFORE upstream repacking.
        w0 = layer.weight.detach().clone()
        if getattr(self, "block_quant", False):
            s0 = layer.weight_scale_inv.detach().clone()
            mode = "block"
        else:
            s0 = layer.weight_scale.detach().clone()
            mode = "per_tensor"
        b0 = layer.bias.detach().clone() if getattr(layer, "bias", None) is not None else None
        orig_process(self, layer)
        resolved_dtype = _resolve_act_dtype(act_dtype, self, b0)
        try:
            N, K = w0.shape
            if mode == "block":
                bs = _method_block_size(self, layer)
                if bs is None:
                    raise ValueError(
                        "block-quant layer without weight_block_size metadata "
                        f"on method or layer (layer {prefix})"
                    )
                scales = _expand_block_scales(s0, N, K, bs)
                packed = prepare_fp8_marlin(
                    w0, scales, bias=b0, group_size=128, act_dtype=resolved_dtype
                )
            else:
                packed = prepare_fp8_marlin(
                    w0,
                    s0.float().to(w0.device),
                    bias=b0,
                    group_size=-1,
                    act_dtype=resolved_dtype,
                )
            layer._bi_packed = packed
            BI_PACKED_COUNT[0] += 1
            logger.info(
                "bi-marlin: packed %s %sx%s mode=%s act_dtype=%s",
                prefix,
                N,
                K,
                mode,
                resolved_dtype,
            )
        except Exception as e:  # pack failure policy is decided by `strict` below
            layer._bi_packed = None
            if strict:
                raise RuntimeError(
                    f"bi-marlin: failed to pack FP8 layer {prefix} "
                    f"({mode}, act_dtype={resolved_dtype}); strict mode "
                    "aborts model loading instead of falling back to stock"
                ) from e
            logger.warning(
                "bi-marlin: pack failed for %s (%r); falling back to stock path",
                prefix,
                e,
            )

    def patched_apply(self, layer, x, bias=None):
        packed = getattr(layer, "_bi_packed", None)
        if packed is None:
            return orig_apply(self, layer, x, bias)
        prefix = getattr(layer, "prefix", "?")
        if x.dtype != packed.act_dtype:
            if strict:
                raise RuntimeError(
                    f"bi-marlin: layer {prefix} was packed for "
                    f"{packed.act_dtype} activations but got {x.dtype}; "
                    "strict mode refuses the silent stock fallback. "
                    "Patch with a matching act_dtype (or None for auto)"
                )
            _warn_once(
                layer,
                "_bi_dtype_warned",
                "bi-marlin: %s packed for %s activations, got %s; "
                "using stock path for this layer",
                prefix,
                packed.act_dtype,
                x.dtype,
            )
            return orig_apply(self, layer, x, bias)
        if bias is not None and packed.bias is None:
            # A bias is being applied at runtime that was not captured at
            # pack time; the kernel path would silently drop it.
            if strict:
                raise RuntimeError(
                    f"bi-marlin: layer {prefix} was packed without bias "
                    "but apply() received one; strict mode refuses to "
                    "drop it silently"
                )
            _warn_once(
                layer,
                "_bi_bias_warned",
                "bi-marlin: %s packed without bias but apply() received "
                "one; using stock path for this layer",
                prefix,
            )
            return orig_apply(self, layer, x, bias)
        # Any runtime bias was already baked into the pack at load time.
        return apply_adaptive_virtual(x.contiguous(), packed)

    Fp8LinearMethod.process_weights_after_loading = patched_process
    Fp8LinearMethod.apply = patched_apply
    _ORIGINALS = (orig_process, orig_apply)
    _PATCH_OPTS = (act_dtype, strict)
    BI_SEEN_COUNT[0] = 0
    BI_PACKED_COUNT[0] = 0
    logger.info(
        "bi-marlin: patched Fp8LinearMethod (act_dtype=%r, strict=%r)",
        act_dtype,
        strict,
    )


def unpatch_vllm_fp8_linear():
    """Restore the original ``Fp8LinearMethod`` methods (no-op if unpatched)."""
    global _ORIGINALS, _PATCH_OPTS
    if _ORIGINALS is None:
        return
    from vllm.model_executor.layers.quantization.fp8 import Fp8LinearMethod

    Fp8LinearMethod.process_weights_after_loading, Fp8LinearMethod.apply = _ORIGINALS
    _ORIGINALS = None
    _PATCH_OPTS = None
    logger.info("bi-marlin: restored stock Fp8LinearMethod")


def verify_bi_packed(expected_layers=None):
    """Assert every FP8 layer seen by the patched loader was packed.

    Call after model load. Raises RuntimeError if any seen layer fell
    back to the stock path, or (when ``expected_layers`` is given) if
    the packed count differs from the expected number of FP8 linear
    layers. Returns the packed-layer count on success.
    """
    seen = BI_SEEN_COUNT[0]
    packed = BI_PACKED_COUNT[0]
    if expected_layers is not None and packed != expected_layers:
        raise RuntimeError(
            f"bi-marlin: expected {expected_layers} packed FP8 layers, "
            f"got {packed} (seen {seen} through the patched loader)"
        )
    if packed != seen:
        raise RuntimeError(
            f"bi-marlin: packed {packed} of {seen} FP8 layers seen by "
            "the patched loader; unpacked layers are running the stock "
            "(non-invariant) path. Check the pack-failure warnings "
            "above, or patch with strict=True to fail at load time"
        )
    return packed
