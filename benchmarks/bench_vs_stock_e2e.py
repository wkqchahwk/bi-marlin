"""Stock-vs-patched vLLM end-to-end comparison (thin subprocess wrapper).

Runs ``examples/vllm_e2e.py`` twice -- once with ``--mode stock`` and once
with ``--mode patched`` -- and prints a comparison table. Separate
processes are required for env isolation: the e2e script sets
VLLM_BATCH_INVARIANT / VLLM_ENABLE_V1_MULTIPROCESSING *before* importing
vLLM, and the bi-marlin patch is an in-process monkeypatch, so neither
can be toggled reliably inside a single process.

Usage:
    python benchmarks/bench_vs_stock_e2e.py
    python benchmarks/bench_vs_stock_e2e.py --model Qwen/Qwen3-0.6B-FP8 \\
        --output-len 32 --out comparison.json
"""

import argparse
import json
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
E2E_SCRIPT = REPO_ROOT / "examples" / "vllm_e2e.py"


def _run_mode(mode, model, output_len, result_path, python):
    cmd = [python, str(E2E_SCRIPT),
           "--mode", mode,
           "--model", model,
           "--output-len", str(output_len),
           "--result-path", str(result_path)]
    print(f"\n=== running: {' '.join(cmd)}", flush=True)
    try:
        subprocess.run(cmd, check=True, cwd=REPO_ROOT)
    except subprocess.CalledProcessError as exc:
        raise SystemExit(
            f"vllm_e2e.py --mode {mode} failed with exit code {exc.returncode}"
        ) from exc
    with open(result_path) as f:
        return json.load(f)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", default="Qwen/Qwen3-0.6B-FP8")
    p.add_argument("--output-len", type=int, default=32)
    p.add_argument("--python", default=sys.executable,
                   help="python interpreter for the subprocesses")
    p.add_argument("--out", default="bench_vs_stock_e2e_results.json",
                   help="combined JSON output path (per-mode JSONs are "
                        "written next to it as vllm_e2e_<mode>.json)")
    args = p.parse_args()

    out_path = Path(args.out).expanduser()
    if not out_path.is_absolute():
        out_path = Path.cwd() / out_path
    stock_path = out_path.with_name("vllm_e2e_stock.json")
    patched_path = out_path.with_name("vllm_e2e_patched.json")

    stock = _run_mode("stock", args.model, args.output_len, stock_path, args.python)
    patched = _run_mode("patched", args.model, args.output_len, patched_path,
                        args.python)

    def fmt(v):
        return "-" if v is None else str(v)

    rows = [
        ("short tokens equal (alone vs batched)",
         stock.get("short_tokens_equal"), patched.get("short_tokens_equal")),
        ("short logprobs equal (alone vs batched)",
         stock.get("short_logprobs_equal"), patched.get("short_logprobs_equal")),
        ("long tokens equal (alone vs batched)",
         stock.get("long_tokens_equal"), patched.get("long_tokens_equal")),
        ("long logprobs equal (alone vs batched)",
         stock.get("long_logprobs_equal"), patched.get("long_logprobs_equal")),
        ("bi-marlin packed layers",
         stock.get("packed_layers"), patched.get("packed_layers")),
        ("decode tok/s (batch16)",
         stock.get("decode_tok_s_batch16"), patched.get("decode_tok_s_batch16")),
    ]
    print("\nmetric                                       stock      patched")
    print("---------------------------------------------------------------")
    for label, s, p_ in rows:
        if isinstance(s, float) and isinstance(p_, float):
            print(f"{label:<45} {s:<10.1f} {p_:.1f}")
        else:
            print(f"{label:<45} {fmt(s):<10} {fmt(p_)}")

    ratio = None
    s_tok, p_tok = stock.get("decode_tok_s_batch16"), patched.get("decode_tok_s_batch16")
    if s_tok and p_tok:
        ratio = p_tok / s_tok
        print(f"\ndecode throughput patched/stock: {ratio:.2f}x")

    combined = {
        "model": args.model,
        "output_len": args.output_len,
        "stock": stock,
        "patched": patched,
        "decode_ratio_patched_over_stock": ratio,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(combined, f, indent=2)
    print(f"wrote {out_path}", flush=True)


if __name__ == "__main__":
    main()
