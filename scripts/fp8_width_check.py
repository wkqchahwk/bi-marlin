"""FP8 exact-integer accumulation width check (CPU only, verified 2026-12-15).

E4M3fn values are all integer multiples of 2^-9; E5M2 values of 2^-16.
If both GEMM operands are raw FP8 (pre-scale core), the exact dot product
is an integer sum whose width is 2*bits(max_int) + log2(K).

Packaged version: the assertions from this script live in
tests/test_cpu_reference.py (CPU-runnable under pytest).
"""
import math

import torch


def check(dtype, name, scale_pow):
    code = torch.arange(256, dtype=torch.uint8).view(dtype)
    f = code.float()
    finite = f[torch.isfinite(f)]
    scale = 2.0**scale_pow
    scaled = finite * scale
    is_int = bool(torch.equal(scaled, scaled.round()))
    maxint = scaled.abs().max().item()
    print(
        f"{name}: finite={finite.numel()} min_pos={finite[finite > 0].min().item():g} "
        f"max={finite.abs().max().item():g} scale=2^{scale_pow} all_int={is_int} "
        f"max_int={maxint:g} bits={math.log2(maxint):.2f}"
    )
    for k in (1024, 4096, 16384, 65536, 1048576):
        bits = 2 * math.log2(maxint) + math.log2(k)
        print(f"  K={k}: signed exact-sum bits ~{bits:.1f} (+1 sign) fits_int64={bits + 1 < 63}")


check(torch.float8_e4m3fn, "E4M3fn", 9)
check(torch.float8_e5m2, "E5M2", 16)
