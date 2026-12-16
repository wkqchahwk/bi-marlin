"""Minimal bi-marlin example: pack once, run at any batch size, bitwise.

Install (from the repository root):
    pip install .          # or: pip install -e .
Run:
    python examples/quickstart.py

Requires a CUDA GPU and nvcc on PATH (the CUDA extension JIT-builds on
first use). Creates a random FP8 E4M3fn weight (4096x4096) with
per-output-channel scales, packs it once with ``prepare_fp8_marlin``,
then runs ``apply_adaptive_virtual`` at M=1 and M=37 and checks that the
M=1 ("needle") row is bitwise identical inside the larger batch.
"""

import torch


def main():
    if not torch.cuda.is_available():
        raise SystemExit("CUDA GPU required")

    from bi_marlin import apply_adaptive_virtual, prepare_fp8_marlin

    torch.manual_seed(0)
    N, K = 4096, 4096

    # Random FP32 weight -> per-output-channel FP8 E4M3fn quantization.
    w_f32 = torch.randn(N, K) * 0.05
    scale = (w_f32.abs().amax(dim=1) / 448.0).clamp(min=1e-8).cuda()
    w_fp8 = (w_f32 / scale.cpu()[:, None]).to(torch.float8_e4m3fn).cuda()

    # One-time packing into Marlin layout; reusable for every batch size.
    packed = prepare_fp8_marlin(w_fp8, scale, group_size=-1)

    # M=1 (single-token decode step).
    needle = torch.randn(1, K).cuda().half()
    y1 = apply_adaptive_virtual(needle, packed)

    # M=37: same needle row first and last among 100x-magnitude filler.
    filler = (100 * torch.randn(36, K)).cuda().half()
    front = apply_adaptive_virtual(torch.cat([needle, filler]), packed)[0:1]
    back = apply_adaptive_virtual(torch.cat([filler, needle]), packed)[-1:]
    assert torch.equal(y1, front), "needle row changed at the front of an M=37 batch"
    assert torch.equal(y1, back), "needle row changed at the back of an M=37 batch"
    print("needle invariance M=1 vs M=37 (front/back): PASS (bitwise equal)")

    # Accuracy spot-check against the FP32 reference at M=37.
    a = (torch.randn(37, K) * 0.5).cuda().half()
    y = apply_adaptive_virtual(a, packed)
    ref = (a.float() @ (w_fp8.float() * scale[:, None]).T).half()
    rel = ((y.float() - ref.float()).abs().max().item()
           / max(ref.float().abs().max().item(), 1e-6))
    print(f"M=37 accuracy vs FP32: rel_err={rel:.2e} (threshold 5e-2)")
    assert rel < 5e-2
    print("quickstart OK")


if __name__ == "__main__":
    main()
