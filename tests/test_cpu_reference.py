"""CPU-only tests: fixed-partition reference + FP8 integer-width claims.

Ports of the research scripts ``scripts/reference_fixed_partition.py`` and
``scripts/fp8_width_check.py`` (packaged copies live in ``scripts/``).
These tests need no GPU and must pass on CPU-only CI:

* per-token FP8 activation scale + fixed-size K blocks + fixed-order merge
  => row output is bitwise invariant to batch size / row position;
* per-tensor dynamic activation scale (amax over the whole batch) => NOT
  invariant, the exact failure mode to guard against in vLLM FP8 configs;
* E4M3fn values are integer multiples of 2^-9 (max_int 229376) and E5M2
  values integer multiples of 2^-16; the exact raw-FP8 dot product at
  K=16384 fits in INT64 for E4M3fn.
"""

import math

import pytest
import torch

K_BLOCK = 256


# --- ported from scripts/reference_fixed_partition.py -----------------------

def quantize_per_token(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Row-independent scale: each row's scale depends only on that row."""
    amax = x.abs().amax(dim=1, keepdim=True).clamp(min=1e-12)
    scale = amax / 448.0  # E4M3fn max
    q = (x / scale).to(torch.float8_e4m3fn)
    return q, scale


def quantize_per_tensor(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Batch-dependent scale: amax over EVERY row (the failure mode)."""
    amax = x.abs().max().clamp(min=1e-12)
    scale = amax / 448.0
    q = (x / scale).to(torch.float8_e4m3fn)
    return q, scale


def matmul_fixed_partition(a_q, a_scale, b_q, b_scale,
                           out_dtype=torch.bfloat16):
    """Fixed-size K blocks, FP32 partials, fixed-order merge. Scale applied
    per row (token) and per output channel afterwards, in fixed order."""
    a = a_q.float()                      # values exact in FP32
    b = b_q.float()
    M, K = a.shape
    N = b.shape[1]
    out = torch.zeros(M, N, dtype=torch.float32)
    for k0 in range(0, K, K_BLOCK):      # fixed size, fixed order
        k1 = min(k0 + K_BLOCK, K)
        out = out + a[:, k0:k1] @ b[k0:k1, :]
    out = out * a_scale * b_scale.unsqueeze(0)
    return out.to(out_dtype)


def needle_test(quantize, label):
    N, K = 512, 1024
    needle = torch.randn(1, K, dtype=torch.float32)
    w = torch.randn(K, N, dtype=torch.float32)
    # per-output-channel weight scale (row-independent by construction)
    w_q_t, w_s_t = quantize_per_token(w.T.contiguous())
    w_q, w_s = w_q_t.T.contiguous(), w_s_t.squeeze(1)  # w_q: (K,N), w_s: (N,)

    def run(rows):
        q, s = quantize(rows)
        return matmul_fixed_partition(q, s, w_q, w_s)

    baseline = run(needle)               # M=1
    filler = torch.randn(63, K, dtype=torch.float32)
    filler_big = 100.0 * filler          # expose batch-global scale coupling
    front = run(torch.cat([needle, filler]))[0]          # needle first
    back = run(torch.cat([filler_big, needle]))[-1]      # needle last, big filler
    ok_front = torch.equal(front, baseline[0])
    ok_back = torch.equal(back, baseline[0])
    print(f"{label}: front_match={ok_front} back_match(big_filler)={ok_back}")
    return ok_front, ok_back


def test_per_token_fixed_partition_is_batch_invariant():
    front, back = needle_test(quantize_per_token, "per-token dynamic")
    assert front and back, "fixed-partition reference must be invariant"


def test_per_tensor_dynamic_scale_breaks_invariance():
    front, back = needle_test(quantize_per_tensor, "per-tensor dynamic")
    assert not (front and back), "per-tensor scale should break invariance as designed"
    assert not back, "100x filler must change the batch-global scale seen by the needle"


# --- ported from scripts/fp8_width_check.py ---------------------------------

def _finite_values(dtype):
    code = torch.arange(256, dtype=torch.uint8).view(dtype)
    f = code.float()
    return f[torch.isfinite(f)]


@pytest.mark.parametrize(
    "dtype,scale_pow,expected_max_int",
    [
        (torch.float8_e4m3fn, 9, 229376),        # 448 * 2^9
        (torch.float8_e5m2, 16, 3758096384),     # 57344 * 2^16
    ],
    ids=["E4M3fn", "E5M2"],
)
def test_fp8_values_are_integer_multiples(dtype, scale_pow, expected_max_int):
    finite = _finite_values(dtype)
    scaled = finite * (2.0**scale_pow)
    assert bool(torch.equal(scaled, scaled.round())), (
        f"every finite {dtype} value must be a multiple of 2^-{scale_pow}")
    assert scaled.abs().max().item() == float(expected_max_int)


def test_e4m3fn_int64_exact_sum_fits_at_k16384():
    max_int = 448 * 2**9
    bits = 2 * math.log2(max_int) + math.log2(16384)
    assert bits + 1 < 63  # +1 sign bit, as reported by fp8_width_check.py
    # Exact integer bound: |sum| <= max_int^2 * K < 2^63.
    assert max_int**2 * 16384 < 2**63


def test_e5m2_int64_exact_sum_does_not_fit_at_k16384():
    max_int = 57344 * 2**16
    bits = 2 * math.log2(max_int) + math.log2(16384)
    assert bits + 1 >= 63
