"""CPU tests for bi_marlin.vllm_integration with a fake vllm module.

A stand-in ``Fp8LinearMethod`` (the v0.35.0 surface the patch uses:
block_quant / weight_block_size / input_dtype, process + apply) is
injected into sys.modules, and the CUDA pack/apply calls are replaced
with fakes. This exercises, without a GPU or a real vLLM install:

* metadata-driven block-scale expansion (canonical (N-blocks, K-blocks)
  layout winning on square layers, where shape guessing is ambiguous);
* act_dtype auto-detection precedence;
* strict (fail-closed) vs default fail-soft pack-failure policy;
* verify_bi_packed() packed/seen accounting;
* apply-time routing: dtype mismatch and un-packed bias fall back to
  stock (or raise in strict mode); a baked bias is honored.
"""

import sys
import types
from pathlib import Path
from typing import ClassVar

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import bi_marlin.vllm_integration as bi_mod
from bi_marlin.vllm_integration import (
    BI_PACKED_COUNT,
    BI_SEEN_COUNT,
    _expand_block_scales,
    _resolve_act_dtype,
    patch_vllm_fp8_linear,
    unpatch_vllm_fp8_linear,
    verify_bi_packed,
)


class _FakeMethod:
    """Stand-in for vllm's Fp8LinearMethod (0.35.0 attribute surface)."""

    block_quant = False
    weight_block_size = None
    input_dtype = torch.float16
    processed: ClassVar[list] = []
    applied: ClassVar[list] = []

    def process_weights_after_loading(self, layer):
        type(self).processed.append(layer)
        layer._orig_processed = True

    def apply(self, layer, x, bias=None):
        type(self).applied.append((layer, x, bias))
        return "stock"


class _FakePacked:
    def __init__(self, act_dtype, bias):
        self.act_dtype = act_dtype
        self.bias = bias


@pytest.fixture()
def fake_class(monkeypatch):
    _FakeMethod.processed = []
    _FakeMethod.applied = []
    fp8_mod = types.ModuleType("vllm.model_executor.layers.quantization.fp8")
    fp8_mod.Fp8LinearMethod = _FakeMethod
    for name in (
        "vllm",
        "vllm.model_executor",
        "vllm.model_executor.layers",
        "vllm.model_executor.layers.quantization",
    ):
        monkeypatch.setitem(sys.modules, name, types.ModuleType(name))
    monkeypatch.setitem(sys.modules, fp8_mod.__name__, fp8_mod)
    yield _FakeMethod
    unpatch_vllm_fp8_linear()


@pytest.fixture()
def fake_pack(monkeypatch):
    captured = {}

    def _prepare(w, scales, bias=None, group_size=-1, act_dtype=None):
        captured.update(
            w=w, scales=scales, bias=bias, group_size=group_size,
            act_dtype=act_dtype,
        )
        return _FakePacked(act_dtype, bias)

    monkeypatch.setattr(bi_mod, "prepare_fp8_marlin", _prepare)
    monkeypatch.setattr(
        bi_mod,
        "apply_adaptive_virtual",
        lambda x, p: ("bi", tuple(x.shape), p.act_dtype),
    )
    return captured


def _layer(n=256, k=256, *, block=False, bias_dtype=None):
    layer = types.SimpleNamespace(
        weight=torch.zeros(n, k, dtype=torch.float8_e4m3fn),
        prefix="test.layer",
        bias=None if bias_dtype is None else torch.zeros(n, dtype=bias_dtype),
    )
    if block:
        nb, kb = (n + 127) // 128, (k + 127) // 128
        layer.weight_scale_inv = torch.arange(
            1, nb * kb + 1, dtype=torch.float32
        ).reshape(nb, kb)
    else:
        layer.weight_scale = torch.ones(1)
    return layer


def _patched(fake_class, fake_pack, *, block=False, bias_dtype=None,
             input_dtype=torch.float16, n=256, k=256, **patch_kwargs):
    patch_vllm_fp8_linear(**patch_kwargs)
    method = fake_class()
    method.block_quant = block
    method.input_dtype = input_dtype
    if block:
        method.weight_block_size = (128, 128)
    layer = _layer(n, k, block=block, bias_dtype=bias_dtype)
    method.process_weights_after_loading(layer)
    return method, layer


# --- _expand_block_scales ----------------------------------------------------

def test_expand_canonical_square_layer():
    # Square block grid (2x2): shape cannot distinguish layouts; the
    # canonical (N-blocks, K-blocks) interpretation must win.
    s0 = torch.tensor([[1.0, 2.0], [3.0, 4.0]])
    out = _expand_block_scales(s0, 256, 256, (128, 128))
    assert out.shape == (2, 256)
    assert out[0, 0].item() == 1.0
    assert out[0, 200].item() == 3.0  # n-block 1, k-block 0 -> s0[1, 0]
    assert out[1, 0].item() == 2.0
    assert out[1, 200].item() == 4.0


def test_expand_canonical_nonsquare():
    s0 = torch.arange(8, dtype=torch.float32).reshape(2, 4)  # N=256, K=512
    out = _expand_block_scales(s0, 256, 512, (128, 128))
    assert out.shape == (4, 256)
    assert out[3, 0].item() == 3.0
    assert out[3, 200].item() == 7.0  # s0[1, 3]


def test_expand_transposed_layout_when_unambiguous():
    s0 = torch.arange(8, dtype=torch.float32).reshape(4, 2)  # (K-blocks, N-blocks)
    out = _expand_block_scales(s0, 256, 512, (128, 128))
    assert out.shape == (4, 256)
    assert out[1, 0].item() == 2.0
    assert out[3, 200].item() == 7.0  # s0[3, 1]


def test_expand_rejects_bad_shape_and_block_size():
    with pytest.raises(ValueError, match="unexpected"):
        _expand_block_scales(torch.zeros(3, 3), 256, 512, (128, 128))
    with pytest.raises(ValueError, match="unsupported"):
        _expand_block_scales(torch.zeros(2, 4), 256, 512, (64, 128))
    with pytest.raises(ValueError, match="unsupported"):
        _expand_block_scales(torch.zeros(2, 4), 256, 512, (128, 64))


# --- _resolve_act_dtype -------------------------------------------------------

def test_resolve_dtype_precedence(monkeypatch):
    bf16_method = types.SimpleNamespace(input_dtype=torch.bfloat16)
    fp16_bias = torch.zeros(4, dtype=torch.float16)
    assert _resolve_act_dtype(torch.float16, bf16_method, fp16_bias) == torch.float16
    assert _resolve_act_dtype(None, bf16_method, fp16_bias) == torch.bfloat16
    no_method_dtype = types.SimpleNamespace(input_dtype=None)
    bf16_bias = torch.zeros(4, dtype=torch.bfloat16)
    assert _resolve_act_dtype(None, no_method_dtype, bf16_bias) == torch.bfloat16
    monkeypatch.setattr(torch, "get_default_dtype", lambda: torch.bfloat16)
    assert _resolve_act_dtype(None, no_method_dtype, None) == torch.bfloat16
    monkeypatch.setattr(torch, "get_default_dtype", lambda: torch.float32)
    assert _resolve_act_dtype(None, no_method_dtype, None) == torch.float16


# --- patch / process / apply routing ------------------------------------------

def test_patch_rejects_bad_act_dtype(fake_class):
    with pytest.raises(ValueError, match="act_dtype"):
        patch_vllm_fp8_linear(act_dtype=torch.float32)


def test_per_tensor_pack_and_apply(fake_class, fake_pack):
    method, layer = _patched(fake_class, fake_pack)
    assert layer._orig_processed is True
    assert fake_pack["group_size"] == -1
    assert fake_pack["act_dtype"] == torch.float16
    assert BI_SEEN_COUNT[0] == 1 and BI_PACKED_COUNT[0] == 1
    x = torch.zeros(2, 256, dtype=torch.float16)
    assert method.apply(layer, x) == ("bi", (2, 256), torch.float16)


def test_block_pack_uses_metadata_canonical_scales(fake_class, fake_pack):
    _method, _layer = _patched(fake_class, fake_pack, block=True)
    assert fake_pack["group_size"] == 128
    scales = fake_pack["scales"]
    assert scales.shape == (2, 256)
    # weight_scale_inv was arange(1..5).reshape(2,2) = [[1,2],[3,4]]
    assert scales[0, 200].item() == 3.0
    assert scales[1, 0].item() == 2.0


def test_auto_dtype_from_model_config(fake_class, fake_pack):
    _method, _layer_obj = _patched(
        fake_class, fake_pack, input_dtype=torch.bfloat16
    )
    assert fake_pack["act_dtype"] == torch.bfloat16


def test_explicit_dtype_overrides_auto(fake_class, fake_pack):
    _patched(
        fake_class, fake_pack, input_dtype=torch.bfloat16,
        act_dtype=torch.float16,
    )
    assert fake_pack["act_dtype"] == torch.float16


def test_apply_dtype_mismatch_falls_back(fake_class, fake_pack):
    method, layer = _patched(fake_class, fake_pack)
    x = torch.zeros(2, 256, dtype=torch.bfloat16)
    assert method.apply(layer, x) == "stock"


def test_apply_unpacked_bias_falls_back(fake_class, fake_pack):
    method, layer = _patched(fake_class, fake_pack)  # no bias on layer
    x = torch.zeros(2, 256, dtype=torch.float16)
    assert method.apply(layer, x, bias=torch.zeros(256)) == "stock"
    assert method.apply(layer, x) == ("bi", (2, 256), torch.float16)


def test_apply_baked_bias_is_honored(fake_class, fake_pack):
    method, layer = _patched(fake_class, fake_pack, bias_dtype=torch.float16)
    x = torch.zeros(2, 256, dtype=torch.float16)
    # Runtime bias arg is ignored because the pack already contains it.
    assert method.apply(layer, x, bias=torch.zeros(256)) == (
        "bi", (2, 256), torch.float16,
    )


# --- strict mode & verification ------------------------------------------------

def _raising_prepare(*_a, **_kw):
    raise RuntimeError("boom")


def test_pack_failure_falls_back_and_verify_fails(fake_class, fake_pack, monkeypatch):
    monkeypatch.setattr(bi_mod, "prepare_fp8_marlin", _raising_prepare)
    method, layer = _patched(fake_class, fake_pack)
    assert layer._bi_packed is None
    assert BI_SEEN_COUNT[0] == 1 and BI_PACKED_COUNT[0] == 0
    with pytest.raises(RuntimeError, match="packed 0 of 1"):
        verify_bi_packed()
    x = torch.zeros(2, 256, dtype=torch.float16)
    assert method.apply(layer, x) == "stock"


def test_strict_pack_failure_raises(fake_class, fake_pack, monkeypatch):
    monkeypatch.setattr(bi_mod, "prepare_fp8_marlin", _raising_prepare)
    patch_vllm_fp8_linear(strict=True)
    method = fake_class()
    with pytest.raises(RuntimeError, match="strict"):
        method.process_weights_after_loading(_layer())


def test_strict_dtype_mismatch_raises(fake_class, fake_pack):
    method, layer = _patched(fake_class, fake_pack, strict=True)
    x = torch.zeros(2, 256, dtype=torch.bfloat16)
    with pytest.raises(RuntimeError, match="strict"):
        method.apply(layer, x)


def test_verify_success_and_expected_count(fake_class, fake_pack):
    _patched(fake_class, fake_pack)
    assert verify_bi_packed() == 1
    assert verify_bi_packed(expected_layers=1) == 1
    with pytest.raises(RuntimeError, match="expected 2"):
        verify_bi_packed(expected_layers=2)


def test_second_patch_with_different_opts_is_noop(fake_class, fake_pack):
    patch_vllm_fp8_linear()
    patch_vllm_fp8_linear(strict=True)  # ignored, first options win
    assert bi_mod._PATCH_OPTS == (None, False)
