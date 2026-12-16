"""CPU reference prototype: fixed-partition FP32 accumulation + needle test.

Demonstrates, on CPU torch:
  1. Per-token FP8 activation scale + fixed-size K blocks + fixed-order
     merge  => row output is bitwise invariant to batch size / row position.
  2. Per-tensor dynamic activation scale => NOT invariant (amax over batch),
     the exact failure mode to guard against in vLLM FP8 configs.

This is a *reference / test-design artifact*, not the production kernel.
Run: python reference_fixed_partition.py

Packaged version: the assertions from this script live in
tests/test_cpu_reference.py (CPU-runnable under pytest).
"""
import torch

torch.manual_seed(0)
K_BLOCK = 256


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


def matmul_fixed_partition(a_q, a_scale, b_q, b_scale, out_dtype=torch.bfloat16):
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


if __name__ == "__main__":
    f1, b1 = needle_test(quantize_per_token, "per-token dynamic")
    f2, b2 = needle_test(quantize_per_tensor, "per-tensor dynamic")
    assert f1 and b1, "fixed-partition reference must be invariant"
    assert not (f2 and b2), "per-tensor scale should break invariance as designed"
    print("OK: reference behaves as specified (per-token invariant, per-tensor not).")
