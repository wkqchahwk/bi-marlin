"""Correctness + batch-invariance tests for bi_marlin (FP16, CUDA GPU).

Pytest port of the research ``src/test_bi_marlin.py``; all original checks
and shapes are kept:

* accuracy vs FP32 reference (rel err < 5e-2): per-channel scales,
  group-128 scales + bias, and the padded 4000x4000 shape;
* fb=2 vs fb=4 bitwise equality (precondition for the adaptive M-switch),
  for both the chunked and the virtual paths;
* needle invariance: baseline M=1 row vs the same row batched front/back
  at M in {2, 16, 17, 32, 33, 64, 65, 128, 256} (chunked ``apply_adaptive``)
  and {32, 33, 128, 256, 512} (virtual path), incl. the fb=2/fb=4 switch
  at M=32/33.

Primary path under test is ``apply_adaptive_virtual``: it is a single
kernel launch for any M (the virtual-parallel kernel internally groups
row chunks), so there is no per-chunk weight reload / Python chunk loop,
and it is what the vLLM integration uses. ``apply_adaptive`` (chunked
C++ loop) is exercised by one dedicated test.

Requires the installed ``bi_marlin`` package and a CUDA GPU (the JIT
extension builds with nvcc on first use). Fast subset: ``pytest -m small``.
"""

from types import SimpleNamespace

import pytest
import torch

try:
    from bi_marlin import (
        apply_adaptive,
        apply_adaptive_virtual,
        apply_chunked,
        apply_virtual,
        prepare_fp8_marlin,
    )
    _IMPORT_ERROR = None
except ImportError as _exc:  # package not installed: skip, don't error at collect
    _IMPORT_ERROR = _exc
    apply_adaptive = apply_adaptive_virtual = apply_chunked = None
    apply_virtual = prepare_fp8_marlin = None

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")

# (N, K, group_size, bias) -- the original regression-suite shapes.
CASES = [
    (4096, 4096, -1, False),
    (11008, 4096, -1, False),
    (4096, 11008, -1, False),
    (2048, 4096, 128, True),
    (4000, 4000, -1, False),  # padded shape (N/K not Marlin-tile multiples)
]
CASE_IDS = [
    "4096x4096-per-channel",
    "11008x4096-per-channel",
    "4096x11008-per-channel",
    "2048x4096-group128-bias",
    "4000x4000-padded",
]
NEEDLE_MS = (2, 16, 17, 32, 33, 64, 65, 128, 256)
VIRTUAL_NEEDLE_MS = (32, 33, 128, 256, 512)


def rel_err(y, ref):
    return ((y.float() - ref.float()).abs().max().item()
            / max(ref.float().abs().max().item(), 1e-6))


def _make_case(N, K, group_size=-1, bias=False, act_dtype=torch.float16):
    """Build (packed, fp32 reference weight, bias tensor) for one shape."""
    g = torch.Generator(device="cpu").manual_seed(0)
    w_f32 = torch.randn(N, K, generator=g) * 0.05
    if group_size == -1:
        scale = (w_f32.abs().amax(dim=1) / 448.0).clamp(min=1e-8).cuda()
        w = (w_f32 / scale.cpu()[:, None]).to(torch.float8_e4m3fn).cuda()
        ref_w = w.float() * scale[:, None]
    else:
        ng = K // group_size
        wg = w_f32.reshape(N, ng, group_size)
        s_ng = (wg.abs().amax(dim=2) / 448.0).clamp(min=1e-8)  # (N, ng)
        w = (wg / s_ng[:, :, None]).reshape(N, K).to(torch.float8_e4m3fn).cuda()
        scale = s_ng.T.contiguous().cuda()
        ref_w = (w.float().reshape(N, ng, group_size)
                 * scale.float().T[:, :, None]).reshape(N, K)
    b = torch.randn(N).cuda().to(act_dtype) if bias else None
    packed = prepare_fp8_marlin(w, scale, bias=b, group_size=group_size,
                                act_dtype=act_dtype)
    return packed, ref_w, b


@pytest.fixture(autouse=True)
def _require_importable_bi_marlin():
    if _IMPORT_ERROR is not None:
        pytest.skip(f"bi_marlin package not importable: {_IMPORT_ERROR}")


@pytest.fixture(scope="module", params=CASES, ids=CASE_IDS)
def case(request):
    """One prepared case per shape, shared by all tests in this module."""
    if _IMPORT_ERROR is not None:
        pytest.skip(f"bi_marlin package not importable: {_IMPORT_ERROR}")
    N, K, group_size, has_bias = request.param
    packed, ref_w, bias = _make_case(N, K, group_size, has_bias)
    return SimpleNamespace(N=N, K=K, group_size=group_size, has_bias=has_bias,
                           packed=packed, ref_w=ref_w, bias=bias)


def _ref(case, a):
    b = case.bias.float() if case.bias is not None else 0
    return (a.float() @ case.ref_w.T + b).half()


def _check_needle(case, apply_fn, m_list, tag):
    needle = torch.randn(1, case.K).cuda().half()
    base = apply_fn(needle, case.packed)
    for M in m_list:
        filler = (100 * torch.randn(M - 1, case.K)).cuda().half()
        front = apply_fn(torch.cat([needle, filler]), case.packed)[0:1]
        back = apply_fn(torch.cat([filler, needle]), case.packed)[-1:]
        assert torch.equal(base, front) and torch.equal(base, back), (
            tag, case.N, case.K, M)


def test_accuracy_virtual(case):
    for M in (1, 37, 256):
        a = (torch.randn(M, case.K) * 0.5).cuda().half()
        y = apply_adaptive_virtual(a, case.packed)
        assert rel_err(y, _ref(case, a)) < 5e-2, (case.N, case.K, M)


def test_needle_invariance_virtual(case):
    _check_needle(case, apply_adaptive_virtual, NEEDLE_MS, "virt")


def test_virtual_fb_switch_invariance(case):
    _check_needle(case, apply_adaptive_virtual, VIRTUAL_NEEDLE_MS, "virt-fbswitch")


def test_fb2_fb4_chunked_bitwise(case):
    # Precondition for apply_adaptive's M-switch; group scales only
    # instantiate fb=2, so there is nothing to compare there.
    if case.group_size != -1:
        pytest.skip("fb=4 not instantiated for group scales")
    for M in (1, 37, 256):
        a = (torch.randn(M, case.K) * 0.5).cuda().half()
        assert torch.equal(apply_chunked(a, case.packed, fixed_m_blocks=2),
                           apply_chunked(a, case.packed, fixed_m_blocks=4)), (
            case.N, case.K, M)


def test_fb2_fb4_virtual_bitwise(case):
    if case.group_size != -1:
        pytest.skip("fb=4 not instantiated for group scales")
    for M in (1, 37, 256):
        a = (torch.randn(M, case.K) * 0.5).cuda().half()
        assert torch.equal(apply_virtual(a, case.packed, fixed_m_blocks=2),
                           apply_virtual(a, case.packed, fixed_m_blocks=4)), (
            case.N, case.K, M)


def test_apply_adaptive_chunked():
    """The chunked (apply_adaptive -> apply_chunked_cpp) path, one shape."""
    packed, ref_w, _ = _make_case(4096, 4096)
    view = SimpleNamespace(N=4096, K=4096, packed=packed, ref_w=ref_w, bias=None)
    for M in (1, 37, 100):
        a = (torch.randn(M, 4096) * 0.5).cuda().half()
        y = apply_adaptive(a, packed)
        assert rel_err(y, _ref(view, a)) < 5e-2, (4096, 4096, M)
    _check_needle(view, apply_adaptive, NEEDLE_MS, "adaptive")


@pytest.mark.small
def test_small_smoke(small_shape):
    """Fast subset (`pytest -m small`): accuracy + needle at one M boundary."""
    N, K = small_shape
    packed, ref_w, _ = _make_case(N, K)
    view = SimpleNamespace(N=N, K=K, packed=packed, ref_w=ref_w, bias=None)
    a = (torch.randn(37, K) * 0.5).cuda().half()
    assert rel_err(apply_adaptive_virtual(a, packed), _ref(view, a)) < 5e-2
    _check_needle(view, apply_adaptive_virtual, (33,), "small")
