"""BF16 correctness + invariance tests for bi_marlin (SM80+ CUDA GPU).

Pytest port of the research ``src/test_bi_marlin_bf16.py``. Skipped (not
failed) without CUDA or below SM80, where the BF16 Marlin kernels are not
instantiated. On SM80+ checks, per shape:

* accuracy vs FP32 reference (bf16 activations, E4M3fn weights), rel < 5e-2;
* fb=2 vs fb=4 bitwise equality under ``apply_virtual``;
* ``apply_adaptive_virtual`` needle invariance at M in
  {32, 33, 128, 256, 512} (incl. the fb=2/fb=4 switch at M=32/33).
"""

from types import SimpleNamespace

import pytest
import torch

try:
    from bi_marlin import apply_adaptive_virtual, apply_virtual, prepare_fp8_marlin
    _IMPORT_ERROR = None
except ImportError as _exc:  # package not installed: skip, don't error at collect
    _IMPORT_ERROR = _exc
    apply_adaptive_virtual = apply_virtual = prepare_fp8_marlin = None

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")

SHAPES = [(4096, 4096), (11008, 4096), (4096, 11008)]
NEEDLE_MS = (32, 33, 128, 256, 512)


@pytest.fixture(autouse=True)
def _require_importable_bi_marlin():
    if _IMPORT_ERROR is not None:
        pytest.skip(f"bi_marlin package not importable: {_IMPORT_ERROR}")


@pytest.fixture(autouse=True)
def _require_sm80(require_cc8):
    """pytest.skip (with reason) on SM<8 hardware; see tests/conftest.py."""
    return require_cc8


@pytest.fixture(scope="module", params=SHAPES,
                ids=[f"{n}x{k}" for n, k in SHAPES])
def case(request):
    if _IMPORT_ERROR is not None:
        pytest.skip(f"bi_marlin package not importable: {_IMPORT_ERROR}")
    N, K = request.param
    g = torch.Generator(device="cpu").manual_seed(0)
    w_f32 = torch.randn(N, K, generator=g) * 0.05
    scale = (w_f32.abs().amax(dim=1) / 448.0).clamp(min=1e-8).cuda()
    w = (w_f32 / scale.cpu()[:, None]).to(torch.float8_e4m3fn).cuda()
    packed = prepare_fp8_marlin(w, scale, group_size=-1,
                                act_dtype=torch.bfloat16)
    ref_w = w.float() * scale[:, None]
    return SimpleNamespace(N=N, K=K, packed=packed, ref_w=ref_w)


def _randn_bf16(M, K):
    return (torch.randn(M, K) * 0.5).cuda().bfloat16()


def _rel(y, ref):
    return ((y.float() - ref.float()).abs().max().item()
            / max(ref.float().abs().max().item(), 1e-6))


def test_bf16_accuracy_virtual(case):
    for M in (1, 37, 256):
        a = _randn_bf16(M, case.K)
        y = apply_adaptive_virtual(a, case.packed)
        ref = (a.float() @ case.ref_w.T).bfloat16()
        assert _rel(y, ref) < 5e-2, (case.N, case.K, M, _rel(y, ref))


def test_bf16_fb2_fb4_virtual_bitwise(case):
    for M in (1, 37, 256):
        a = _randn_bf16(M, case.K)
        assert torch.equal(apply_virtual(a, case.packed, fixed_m_blocks=2),
                           apply_virtual(a, case.packed, fixed_m_blocks=4)), (
            case.N, case.K, M)


def test_bf16_virtual_needle_invariance(case):
    needle = torch.randn(1, case.K).cuda().bfloat16()
    base = apply_adaptive_virtual(needle, case.packed)
    for M in NEEDLE_MS:
        filler = (100 * torch.randn(M - 1, case.K)).cuda().bfloat16()
        front = apply_adaptive_virtual(torch.cat([needle, filler]), case.packed)[0:1]
        back = apply_adaptive_virtual(torch.cat([filler, needle]), case.packed)[-1:]
        assert torch.equal(base, front) and torch.equal(base, back), (case.N, case.K, M)
