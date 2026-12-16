"""Decode benchmark: bi-marlin (apply_adaptive_virtual) vs baseline.

For each (N, K) weight shape and batch size M, times our single-launch
virtual path against a baseline in the same session, interleaved across
rounds (median timing, as in the research harness). The baseline is
upstream vLLM's auto-config Marlin (``apply_fp8_marlin_linear``) when
vLLM is importable; otherwise a cached-dequant FP16/BF16 GEMM
(``A @ W_deq.T``) is used. Reports effective GB/s (1 byte/param) and the
baseline/ours time ratio, and writes JSON with device name / compute
capability / torch version.

Usage:
    python benchmarks/bench_decode.py --out results.json
    python benchmarks/bench_decode.py --shapes 4096x4096,11008x4096 \\
        --M-list 1,8,32,128,256 --dtype bf16 --check-invariance
"""

import argparse
import inspect
import json
import statistics
import time

import torch


def _parse_shapes(s):
    """Parse a comma-separated NxK list, e.g. '4096x4096,11008x4096'."""
    shapes = []
    for part in s.split(","):
        part = part.strip()
        if not part:
            continue
        try:
            n, k = part.lower().split("x")
            n, k = int(n), int(k)
        except ValueError as exc:
            raise argparse.ArgumentTypeError(f"shape must be NxK, got {part!r}") from exc
        if n <= 0 or k <= 0:
            raise argparse.ArgumentTypeError(f"shape dims must be positive, got {part!r}")
        shapes.append((n, k))
    if not shapes:
        raise argparse.ArgumentTypeError(f"no shapes given: {s!r}")
    return shapes


def _parse_m_list(s):
    try:
        ms = [int(x) for x in s.split(",") if x.strip()]
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"M-list must be comma-separated ints, got {s!r}") from exc
    if not ms or any(m <= 0 for m in ms):
        raise argparse.ArgumentTypeError(f"M-list values must be positive, got {s!r}")
    return ms


def bench(fn, warmup=10, iters=50):
    """Median wall time over `iters` synced iterations (research harness)."""
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    times = []
    for _ in range(iters):
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        fn()
        torch.cuda.synchronize()
        times.append(time.perf_counter() - t0)
    return statistics.median(times)


def bench_interleaved(methods, warmup=10, iters=50, rounds=3):
    """Interleave methods across rounds (alternating order) and return the
    median of per-round medians, so slow thermal/clock drift affects all
    methods symmetrically."""
    samples = {name: [] for name in methods}
    for r in range(rounds):
        items = list(methods.items())
        if r % 2 == 1:
            items.reverse()
        for name, fn in items:
            samples[name].append(
                bench(fn, warmup=warmup if r == 0 else 0, iters=iters))
    return {name: statistics.median(vals) for name, vals in samples.items()}


def _load_upstream():
    """Upstream vLLM auto-Marlin FP8 path (apply + quantize + workspace)."""
    import vllm
    from vllm.model_executor.layers.quantization.utils.marlin_utils_fp8 import (
        apply_fp8_marlin_linear,
        marlin_quant_fp8_torch,
    )

    try:
        from vllm.model_executor.layers.quantization.utils.marlin_utils import (
            marlin_make_workspace_new,
        )
    except ImportError:
        from vllm.model_executor.layers.quantization.utils.marlin_utils_fp8 import (
            marlin_make_workspace_new,
        )
    return vllm.__version__, apply_fp8_marlin_linear, marlin_quant_fp8_torch, marlin_make_workspace_new


def _make_upstream_call(upstream, w_deq, N, K):
    _, apply_fn, quant_fn, make_ws = upstream
    _, qw, ms = quant_fn(w_deq, -1)
    try:
        ws = make_ws(torch.device("cuda"))
    except TypeError:
        ws = make_ws(torch.device("cuda"), 4)
    params = inspect.signature(apply_fn).parameters

    def call(a):
        kwargs = {"input": a, "weight": qw, "weight_scale": ms,
                  "workspace": ws, "size_n": N, "size_k": K, "bias": None}
        kwargs = {k: v for k, v in kwargs.items() if k in params}
        return apply_fn(**kwargs)

    return call


def _needle_ok(packed, K, act_dtype, seed_M=37):
    from bi_marlin import apply_adaptive_virtual

    torch.manual_seed(0)
    needle = torch.randn(1, K).cuda().to(act_dtype)
    base = apply_adaptive_virtual(needle, packed)
    filler = (100 * torch.randn(seed_M - 1, K)).cuda().to(act_dtype)
    front = apply_adaptive_virtual(torch.cat([needle, filler]), packed)[0:1]
    back = apply_adaptive_virtual(torch.cat([filler, needle]), packed)[-1:]
    return bool(torch.equal(base, front) and torch.equal(base, back))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--shapes", type=_parse_shapes,
                   default=[(4096, 4096), (11008, 4096), (4096, 11008)],
                   help="comma-separated NxK shapes "
                        "(default: 4096x4096,11008x4096,4096x11008)")
    p.add_argument("--M-list", dest="m_list", type=_parse_m_list, default=None,
                   help="comma-separated batch sizes (default: 1,8,32,128,256)")
    p.add_argument("--dtype", choices=("fp16", "bf16"), default="fp16")
    p.add_argument("--iters", type=int, default=50)
    p.add_argument("--warmup", type=int, default=10)
    p.add_argument("--rounds", type=int, default=3,
                   help="interleaving rounds for the median-of-medians")
    p.add_argument("--check-invariance", action="store_true",
                   help="spot-check needle invariance of our path at M=37")
    p.add_argument("--out", default="results.json",
                   help="JSON output path (default: results.json in CWD)")
    args = p.parse_args()

    shapes = args.shapes
    m_list = args.m_list if args.m_list else [1, 8, 32, 128, 256]
    if args.iters <= 0 or args.warmup < 0 or args.rounds <= 0:
        raise SystemExit("--iters/--rounds must be positive, --warmup non-negative")

    if not torch.cuda.is_available():
        raise SystemExit("CUDA GPU required")

    from bi_marlin import apply_adaptive_virtual, prepare_fp8_marlin

    act_dtype = torch.float16 if args.dtype == "fp16" else torch.bfloat16
    if act_dtype == torch.bfloat16 and torch.cuda.get_device_capability()[0] < 8:
        raise SystemExit("BF16 path needs SM80+ (device CC "
                         f"{torch.cuda.get_device_capability()})")

    try:
        upstream = _load_upstream()
        upstream_status = f"available (vllm {upstream[0]})"
    except Exception as exc:  # noqa: BLE001 - vllm missing/version drift: dequant baseline
        upstream = None
        upstream_status = f"unavailable ({exc!r}); using cached dequant baseline"

    props = torch.cuda.get_device_properties(0)
    cc = torch.cuda.get_device_capability(0)
    results = []
    for (N, K) in shapes:
        g = torch.Generator(device="cpu").manual_seed(11)
        w_f32 = torch.randn(N, K, generator=g) * 0.05
        scale = (w_f32.abs().amax(dim=1) / 448.0).clamp(min=1e-8)
        w_fp8 = (w_f32 / scale[:, None]).to(torch.float8_e4m3fn).cuda()
        scale = scale.cuda()
        packed = prepare_fp8_marlin(w_fp8, scale, group_size=-1,
                                    act_dtype=act_dtype)
        w_deq = (w_fp8.float() * scale[:, None]).to(act_dtype).contiguous()

        baseline_kind, baseline_call = "cached_dequant", None
        if upstream is not None:
            try:
                baseline_call = _make_upstream_call(upstream, w_deq, N, K)
                baseline_kind = "upstream_auto_marlin"
            except Exception as exc:  # noqa: BLE001 - upstream API drift: cached dequant fallback
                print(f"upstream Marlin setup failed for {N}x{K} ({exc!r}); "
                      "falling back to cached dequant baseline", flush=True)
        if baseline_call is None:
            baseline_call = lambda a, w=w_deq: a @ w.T

        row_extra = {}
        if args.check_invariance:
            row_extra["needle_invariance_M37"] = _needle_ok(
                packed, K, act_dtype)

        for M in m_list:
            a = (torch.randn(M, K) * 0.5).cuda().to(act_dtype)
            methods = {
                "ours": lambda a=a, p=packed: apply_adaptive_virtual(a, p),
                "baseline": lambda a=a, bc=baseline_call: bc(a),
            }
            med = bench_interleaved(methods, warmup=args.warmup,
                                    iters=args.iters, rounds=args.rounds)
            row = {
                "N": N, "K": K, "M": M,
                "ours_s": med["ours"],
                "ours_eff_GBs": N * K / med["ours"] / 1e9,
                "baseline_kind": baseline_kind,
                "baseline_s": med["baseline"],
                "baseline_eff_GBs": N * K / med["baseline"] / 1e9,
                "ratio_vs_baseline": med["baseline"] / med["ours"],
                **row_extra,
            }
            if baseline_kind == "upstream_auto_marlin":
                row["ratio_vs_auto"] = row["ratio_vs_baseline"]
            results.append(row)
            print(f"N={N} K={K} M={M}: ours={med['ours']*1e3:.3f}ms "
                  f"({row['ours_eff_GBs']:.1f}GB/s) "
                  f"{baseline_kind}={med['baseline']*1e3:.3f}ms "
                  f"({row['baseline_eff_GBs']:.1f}GB/s) "
                  f"ratio_vs_baseline={row['ratio_vs_baseline']:.2f}x", flush=True)

    out = {
        "device_name": props.name,
        "gpu_sku": props.name,
        "compute_capability": f"{cc[0]}.{cc[1]}",
        "torch_version": torch.__version__,
        "cuda_version": torch.version.cuda,
        "dtype": args.dtype,
        "config": {"iters": args.iters, "warmup": args.warmup,
                   "rounds": args.rounds,
                   "check_invariance": args.check_invariance},
        "upstream_auto_marlin": upstream_status,
        "results": results,
    }
    with open(args.out, "w") as f:
        json.dump(out, f, indent=2)
    print(f"wrote {args.out}", flush=True)


if __name__ == "__main__":
    main()
