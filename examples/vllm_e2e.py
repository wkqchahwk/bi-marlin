"""End-to-end vLLM test: FP8 model with/without the bi-marlin patch.

Greedy outputs (tokens + top logprobs) for a prompt generated alone must
be bitwise identical to the same prompt generated inside a batch, and
decode throughput is measured at batch 16. Default model:
Qwen/Qwen3-0.6B-FP8 (block-128 FP8).

Usage:
    python examples/vllm_e2e.py --mode patched --result-path e2e_patched.json
    python examples/vllm_e2e.py --mode stock   --result-path e2e_stock.json
    python benchmarks/bench_vs_stock_e2e.py     # runs both, prints a table

Install first:  pip install .   (bi-marlin)  and  pip install vllm
"""

import argparse
import json
import os
import time
from pathlib import Path

import torch


def _parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--mode", choices=("patched", "stock"), default="patched",
                   help="patched = bi-marlin FP8 path; stock = upstream vLLM")
    p.add_argument("--model", default="Qwen/Qwen3-0.6B-FP8")
    p.add_argument("--output-len", type=int, default=32,
                   help="max_tokens for the invariance generations")
    p.add_argument("--result-path", default="vllm_e2e_results.json",
                   help="where to write the JSON result (default: CWD)")
    return p.parse_args()


def _packed_count(patch_result, integration_module):
    """Best-effort packed-layer count from patch_vllm_fp8_linear()'s return
    value (int / dict / list) or from module-level counters, if exposed."""
    for cand in (patch_result,
                 getattr(integration_module, "PACKED_COUNT", None),
                 getattr(integration_module, "packed_count", None),
                 getattr(integration_module, "PACKED_LAYERS", None)):
        if isinstance(cand, bool):
            continue
        if isinstance(cand, int):
            return cand
        if isinstance(cand, dict):
            for key in ("packed_layers", "packed_count", "count"):
                if isinstance(cand.get(key), int):
                    return cand[key]
        if isinstance(cand, (list, tuple)):
            return len(cand)
    return None


def _top_logprobs(out):
    lp = out.outputs[0].logprobs
    vals = []
    for i, tok in enumerate(out.outputs[0].token_ids):
        entry = lp[i].get(tok) if lp else None
        vals.append(entry.logprob if entry is not None else None)
    return vals


def main():
    args = _parse_args()

    # IMPORTANT: these env vars must be set BEFORE importing vllm -- vLLM
    # snapshots its configuration from the environment at import/init time,
    # so setting them afterwards would silently not take effect.
    #  * VLLM_BATCH_INVARIANT: "1" requests vLLM's batch-invariant mode in
    #    patched runs (stock runs keep the default "0").
    #  * VLLM_ENABLE_V1_MULTIPROCESSING=0: keeps workers in-process, so the
    #    main-process monkeypatch from patch_vllm_fp8_linear() actually
    #    applies to the layers that execute the model.
    os.environ["VLLM_BATCH_INVARIANT"] = "0" if args.mode == "stock" else "1"
    os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"

    if not torch.cuda.is_available():
        raise SystemExit("CUDA GPU required")

    try:
        from vllm import LLM, SamplingParams
    except ImportError as exc:
        raise SystemExit(
            "vLLM is required for this example (pip install vllm); "
            f"import failed: {exc}") from exc

    integration = None
    patch_result = None
    if args.mode == "patched":
        import bi_marlin
        from bi_marlin import vllm_integration

        integration = vllm_integration
        load_ext = getattr(bi_marlin, "_load_ext", None)
        if callable(load_ext):
            load_ext()
            print("ext loaded", flush=True)
        patch_result = vllm_integration.patch_vllm_fp8_linear()
    else:
        print("stock mode: no patch", flush=True)

    llm = LLM(model=args.model, dtype="float16", gpu_memory_utilization=0.85,
              max_model_len=4096, enforce_eager=True, seed=0)
    sp = SamplingParams(temperature=0, max_tokens=args.output_len, logprobs=5)
    p_short = "The capital of France is"
    p_long = ("Artificial intelligence is transforming the world. " * 40)
    fillers = [f"Question {i}: What is {i} plus {i}?" for i in range(5)]

    res = {"mode": args.mode, "model": args.model, "output_len": args.output_len}

    alone_short = llm.generate([p_short], sp)[0]
    batched = llm.generate(fillers[:2] + [p_short] + fillers[2:], sp)
    mid_short = batched[2]
    res["short_tokens_equal"] = (
        list(alone_short.outputs[0].token_ids) == list(mid_short.outputs[0].token_ids))
    res["short_logprobs_equal"] = _top_logprobs(alone_short) == _top_logprobs(mid_short)
    print(f"short alone-vs-batched tokens={res['short_tokens_equal']} "
          f"logprobs={res['short_logprobs_equal']}", flush=True)

    alone_long = llm.generate([p_long], sp)[0]
    batched_long = llm.generate(fillers + [p_long], sp)[-1]
    res["long_tokens_equal"] = (
        list(alone_long.outputs[0].token_ids) == list(batched_long.outputs[0].token_ids))
    res["long_logprobs_equal"] = _top_logprobs(alone_long) == _top_logprobs(batched_long)
    print(f"long alone-vs-batched tokens={res['long_tokens_equal']} "
          f"logprobs={res['long_logprobs_equal']}", flush=True)

    # Decode throughput: batch 16 x 128 tokens, greedy.
    prompts = [f"Prompt {i}: Tell me a story about topic {i}." for i in range(16)]
    sp_bench = SamplingParams(temperature=0, max_tokens=128)
    t0 = time.time()
    llm.generate(prompts, sp_bench)
    dt = time.time() - t0
    res["decode_tok_s_batch16"] = 16 * 128 / dt
    res["decode_s_batch16"] = dt
    res["packed_layers"] = (0 if args.mode == "stock"
                            else _packed_count(patch_result, integration))
    res["short_tokens"] = list(alone_short.outputs[0].token_ids)
    res["long_tokens"] = list(alone_long.outputs[0].token_ids)
    print(f"decode batch16 tok/s={res['decode_tok_s_batch16']:.1f} in {dt:.1f}s",
          flush=True)

    out_path = Path(args.result_path)
    if out_path.parent != Path(""):
        out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(res, f, indent=2)
    print("E2E_DONE", flush=True)


if __name__ == "__main__":
    main()
