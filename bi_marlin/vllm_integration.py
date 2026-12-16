"""Optional vLLM integration: route FP8 linear layers through BI-Marlin.

This module monkey-patches ``Fp8LinearMethod`` so packed FP8 weights are
repacked once at load time (``prepare_fp8_marlin``) and subsequent calls
run the batch-invariant kernel (``apply_adaptive_virtual``) instead of
the stock Marlin path. If packing fails for a layer, that layer keeps
``_bi_packed = None`` and silently falls back to the stock path.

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

- v1 scope: only FP16 activations are patched (the default
  ``act_dtype``). BF16 activations fall through to the stock path, even
  though the kernel itself supports BF16 on SM80+.

Block-quantized checkpoints with 128x128 weight scales are supported
(packed as group-128 scales); per-tensor scaled weights are supported
with ``group_size=-1``.

``vllm`` is imported lazily inside :func:`patch_vllm_fp8_linear`, so
importing this module does not require vLLM (or a GPU).
"""

import logging

import torch

from ._core import apply_adaptive_virtual, prepare_fp8_marlin

__all__ = [
    "BI_PACKED_COUNT",
    "patch_vllm_fp8_linear",
    "unpatch_vllm_fp8_linear",
]

logger = logging.getLogger(__name__)

# One-element counter (mutated in place by the patched loader) counting
# layers successfully packed since import.
BI_PACKED_COUNT = [0]

# (process_weights_after_loading, apply) of the unpatched class, or None.
_ORIGINALS = None


def patch_vllm_fp8_linear(act_dtype=torch.float16):
    """Monkey-patch ``Fp8LinearMethod`` to use BI-Marlin for FP8 linears.

    Call before creating the vLLM engine / loading the model. Idempotent:
    calling it again while already patched is a no-op. Use
    :func:`unpatch_vllm_fp8_linear` to restore the stock methods.
    """
    global _ORIGINALS
    if _ORIGINALS is not None:
        return
    from vllm.model_executor.layers.quantization.fp8 import Fp8LinearMethod

    orig_process = Fp8LinearMethod.process_weights_after_loading
    orig_apply = Fp8LinearMethod.apply

    def patched_process(self, layer):
        # Capture original FP8 weights/scales BEFORE upstream repacking.
        w0 = layer.weight.detach().clone()
        if self.block_quant:
            s0 = layer.weight_scale_inv.detach().clone()
            mode = "block"
        else:
            s0 = layer.weight_scale.detach().clone()
            mode = "per_tensor"
        b0 = layer.bias.detach().clone() if getattr(layer, "bias", None) is not None else None
        orig_process(self, layer)
        try:
            N, K = w0.shape
            if mode == "block":
                bs_n, bs_k = self.weight_block_size
                assert bs_k == 128 and bs_n == 128, self.weight_block_size
                # Checkpoint layout is (N/128, K/128); our group scales are
                # (K/128, N). Expand along N then transpose.
                if s0.shape == (K // bs_k, (N + bs_n - 1) // bs_n):
                    scales = s0.float().repeat_interleave(bs_n, dim=1)[:, :N].contiguous()
                else:
                    assert s0.shape == ((N + bs_n - 1) // bs_n, K // bs_k), s0.shape
                    scales = s0.float().repeat_interleave(bs_n, dim=0)[:N].T.contiguous()
                packed = prepare_fp8_marlin(
                    w0, scales, bias=b0, group_size=128, act_dtype=act_dtype
                )
            else:
                packed = prepare_fp8_marlin(
                    w0,
                    s0.float().to(w0.device),
                    bias=b0,
                    group_size=-1,
                    act_dtype=act_dtype,
                )
            layer._bi_packed = packed
            BI_PACKED_COUNT[0] += 1
            prefix = getattr(layer, "prefix", "?")
            logger.info("bi-marlin: packed %s %sx%s mode=%s", prefix, N, K, mode)
        except Exception as e:  # noqa: BLE001 - any pack failure falls back to stock
            layer._bi_packed = None
            logger.warning("bi-marlin: pack failed (%r); falling back to stock path", e)

    def patched_apply(self, layer, x, bias=None):
        packed = getattr(layer, "_bi_packed", None)
        if packed is not None and x.dtype == act_dtype:
            return apply_adaptive_virtual(x.contiguous(), packed)
        return orig_apply(self, layer, x, bias)

    Fp8LinearMethod.process_weights_after_loading = patched_process
    Fp8LinearMethod.apply = patched_apply
    _ORIGINALS = (orig_process, orig_apply)
    logger.info("bi-marlin: patched Fp8LinearMethod")


def unpatch_vllm_fp8_linear():
    """Restore the original ``Fp8LinearMethod`` methods (no-op if unpatched)."""
    global _ORIGINALS
    if _ORIGINALS is None:
        return
    from vllm.model_executor.layers.quantization.fp8 import Fp8LinearMethod

    Fp8LinearMethod.process_weights_after_loading, Fp8LinearMethod.apply = _ORIGINALS
    _ORIGINALS = None
    logger.info("bi-marlin: restored stock Fp8LinearMethod")
