"""CPU tests for bi_marlin._core input validation.

The checks in prepare_fp8_marlin / apply_* raise TypeError/ValueError
*before* the CUDA extension is loaded, so misuse (wrong dtype, wrong K,
non-finite scales, CPU tensors) can be verified without a GPU. These
tests must pass on CPU-only CI.
"""

import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from bi_marlin._core import (
    PackedFP8,
    apply_adaptive_virtual,
    apply_chunked_cpp,
    prepare_fp8_marlin,
)


def _fake_packed(act_dtype=torch.float16, size_k=8):
    return PackedFP8(
        qweight=None,
        scales=None,
        bias=None,
        size_n=4,
        size_k=size_k,
        padded_n=4,
        padded_k=size_k,
        group_size=-1,
        act_dtype=act_dtype,
    )


def _cpu_fp8(n=4, k=8):
    return torch.randn(n, k).to(torch.float8_e4m3fn)


def test_prepare_rejects_wrong_weight_dtype():
    w = torch.randn(4, 8).half()  # fp16, not float8_e4m3fn
    with pytest.raises(ValueError, match="float8_e4m3fn"):
        prepare_fp8_marlin(w, torch.ones(4))


def test_prepare_rejects_nonfinite_scale():
    s = torch.ones(4)
    s[0] = float("nan")
    with pytest.raises(ValueError, match="non-finite"):
        prepare_fp8_marlin(_cpu_fp8(), s)


def test_prepare_rejects_cpu_weights():
    with pytest.raises(ValueError, match="CUDA"):
        prepare_fp8_marlin(_cpu_fp8(), torch.ones(4))


def test_prepare_rejects_bad_scale_shape():
    with pytest.raises(ValueError, match="w_scale"):
        prepare_fp8_marlin(_cpu_fp8(), torch.ones(3))


def test_prepare_rejects_unsupported_group_size():
    with pytest.raises(ValueError, match="group_size"):
        prepare_fp8_marlin(_cpu_fp8(), torch.ones(4), group_size=64)


def test_prepare_rejects_bad_bias():
    with pytest.raises(ValueError, match="bias"):
        prepare_fp8_marlin(_cpu_fp8(), torch.ones(4), bias=torch.ones(3))


def test_apply_rejects_dtype_mismatch():
    packed = _fake_packed(act_dtype=torch.float16)
    a = torch.randn(2, 8).bfloat16()
    with pytest.raises(ValueError, match="dtype"):
        apply_adaptive_virtual(a, packed)


def test_apply_rejects_cpu_activations():
    packed = _fake_packed()
    with pytest.raises(ValueError, match="CUDA"):
        apply_adaptive_virtual(torch.randn(2, 8).half(), packed)


def test_apply_rejects_k_mismatch():
    packed = _fake_packed(size_k=8)
    with pytest.raises(ValueError, match="K="):
        apply_chunked_cpp(torch.randn(2, 4).half(), packed)


def test_apply_rejects_non_tensor():
    with pytest.raises(TypeError, match="torch.Tensor"):
        apply_adaptive_virtual("not-a-tensor", _fake_packed())
