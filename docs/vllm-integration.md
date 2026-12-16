# vLLM integration

How to run vLLM with BI-Marlin replacing the FP8 linear path, what the patch does, and how to debug it when something does not apply.

## Requirements and version caveat

- Standard BI-Marlin requirements (Python ≥ 3.10, PyTorch 2.x with CUDA, `nvcc`, SM75+ GPU) — see the Requirements table in the [README](../README.md).
- **Pin and test against your vLLM version.** The patch hooks vLLM-internal methods (`Fp8LinearMethod.process_weights_after_loading` and `Fp8LinearMethod.apply`), which are not a stable public API and can change between vLLM releases. The research end-to-end run (Qwen3-0.6B-FP8) validated the mechanism on **vLLM 0.35.0** (recovered from the research archive's e2e log under `kaggle/output_e2e/`, which records `vllm preinstalled 0.35.0`; the exact PyTorch/CUDA patch versions were not recorded there). Treat 0.35.0 as the tested version and any other release as *to be verified on your pinned version*, ideally with the needle test in [results.md](results.md) before relying on invariance in production.
- The model must use FP8 linear layers (`Fp8LinearMethod`). The patch intercepts activations matching its `act_dtype` — FP16 by default, which is the measured v1 setup (see fallback behavior below).

## Quickstart (end-to-end)

Set both environment variables **before** importing vLLM, apply the patch **before** loading the model, then run vLLM as usual:

```python
import os

os.environ["VLLM_BATCH_INVARIANT"] = "1"
os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"  # in-process workers so the patch applies

from bi_marlin.vllm_integration import patch_vllm_fp8_linear

patch_vllm_fp8_linear()

from vllm import LLM, SamplingParams

llm = LLM(
    model="Qwen/Qwen3-0.6B-FP8",
    dtype="float16",
    gpu_memory_utilization=0.85,
    max_model_len=4096,
    enforce_eager=True,
    seed=0,
)

sp = SamplingParams(temperature=0, max_tokens=32, logprobs=5)
prompt = "The capital of France is"

alone = llm.generate([prompt], sp)[0]
batched = llm.generate(["Question 1: What is 1 plus 1?", prompt, "Question 2: What is 2 plus 2?"], sp)[1]

# With the patch active and a covered configuration, these match bitwise:
same_tokens = alone.outputs[0].token_ids == batched.outputs[0].token_ids
```

Notes on the settings above, mirroring the measured research setup:

- `VLLM_BATCH_INVARIANT=1` enables upstream's batch-invariant mode for the parts BI-Marlin does not replace (attention, norms, collectives, …). BI-Marlin **complements** it; it does not replace it.
- `VLLM_ENABLE_V1_MULTIPROCESSING=0` keeps workers in-process. The patch is a monkeypatch on the vLLM class; in separate worker processes it would not be inherited, so patched layers would silently not apply.
- `enforce_eager=True` matches the measured e2e setup. CUDA-graph/compiled serving was not part of the validated e2e configuration.

## How the patch works

`patch_vllm_fp8_linear()` replaces two methods on `Fp8LinearMethod`:

1. **`process_weights_after_loading` (wrap).** Before upstream repacks the layer's weights, the wrapper clones the original FP8 `weight`, the weight scale, and any bias. It then calls the original method, and packs the captured tensors once via `prepare_fp8_marlin`, storing the result on the layer (e.g. as `layer._bi_packed`). Packing happens once at load — never per forward.
2. **`apply` (wrap).** At forward time, if the layer has packed weights and the activation dtype matches the patch's `act_dtype` (FP16 by default), the wrapper returns `apply_adaptive_virtual(x, packed)` (bias is already inside the pack). Otherwise it delegates to the original upstream `apply`.

**Block-quant scale expansion.** For block-quantized checkpoints the activation scheme uses block scales, which BI-Marlin consumes as group-128 scales shaped `(K/128, N)`. The patch expands the checkpoint's block scales along `N` (`repeat_interleave` by block size 128, then truncate/transpose as needed) to that layout, asserting 128×128 blocks — matching the Qwen3-0.6B-FP8 checkpoint layout. Non-block (per-tensor weight scale) layers are packed with `group_size=-1`.

## Fallback behavior

The patch is deliberately fail-soft per layer; a layer that cannot use BI-Marlin simply runs the stock upstream path:

| Situation | Behavior |
|---|---|
| Packing fails for a layer (exception during `prepare_fp8_marlin`) | Packed weights are discarded for that layer; stock path is used. Watch for the "packing failed … falling back" log line. |
| No packed weights on the layer | Stock upstream `apply`. |
| Activation dtype differs from the patch's `act_dtype` (e.g. BF16 activations with the default FP16 patch) | **Stock path.** The kernel itself supports BF16 on SM80+, and `patch_vllm_fp8_linear(act_dtype=...)` accepts a dtype, but the measured v1 end-to-end setup was the FP16 default — a BF16 configuration with the default patch gets no benefit and no invariance from BI-Marlin. |
| Patch applied after model load, or workers are separate processes (multiprocessing on) | Patch never sees the layers; everything runs stock. See troubleshooting. |

`unpatch_vllm_fp8_linear()` (see [api.md](api.md)) restores the original upstream methods. Otherwise, restarting the process in a fresh interpreter is the simplest way to drop the patch.

## Troubleshooting

- **No "BI packed" lines / packed count is 0 at load.**
  Check, in order: (1) `patch_vllm_fp8_linear()` was called *before* `LLM(...)` construction; (2) `VLLM_ENABLE_V1_MULTIPROCESSING=0` was set before importing vLLM (a separate-process worker will not inherit the monkeypatch); (3) the model actually loads `Fp8LinearMethod` layers (a non-FP8 checkpoint has nothing to patch); (4) your vLLM version still exposes `process_weights_after_loading`/`apply` with the expected signatures.
- **Verify the patched-layer count.** The patch logs/counters each successfully packed layer. For the measured Qwen3-0.6B-FP8 run the count was **112/112** FP8 layers. Your model's count will differ — the check is simply *packed count == number of FP8 linear layers*; anything less means some layers silently fell back (look for packing-failure log lines).
- **Tokens differ alone vs batched despite the patch.**
  Confirm `VLLM_BATCH_INVARIANT=1` was set in the *serving* process environment (not just the shell that launched an unrelated client), that activations are FP16 end-to-end, and that the checkpoint's activation scheme is not dynamic per-tensor (which no GEMM can make invariant — see [design.md](design.md)). Also remember the patch covers only FP8 linears: attention/norm determinism comes from upstream's batch-invariant mode, so a mismatch can also originate outside the GEMM.
- **BF16 model shows no speedup / no invariance gain.** Expected with the default patch: BF16 activations fall back to stock because `patch_vllm_fp8_linear()` defaults to `act_dtype=torch.float16`. Either run FP16 activations, pass `act_dtype=torch.bfloat16` on an SM80+ build (kernel-level BF16 is validated; the BF16 *patch* path was not part of the measured e2e setup), or use the kernel-level BF16 API directly ([api.md](api.md)).
- **First forward is slow.** The CUDA extension is JIT-built on first use; that is a one-time compile cost, not a per-request cost.
- **Upstream upgrade broke the patch.** Internal vLLM APIs move. Re-check the two hooked method signatures against your new vLLM version, then re-run a needle/invariance check before trusting outputs.

## Relation to upstream `VLLM_BATCH_INVARIANT=1`

Upstream batch invariance is a *system* property: deterministic attention and norms, fixed-config matmuls where supported, fixed-order collectives — and, for FP8, a fallback that dequantizes weights to BF16 per call for kernel families (Marlin, on SM75/SM80 without FP8 tensor cores) that upstream does not classify as invariant. BI-Marlin fills exactly that FP8-linear hole with a fixed-schedule Marlin variant, and leaves the rest of the system to upstream. Setting `VLLM_BATCH_INVARIANT=1` without the patch still helps the non-GEMM parts; setting the patch without the env var gives you an invariant GEMM inside an otherwise batch-dependent stack. You want both.
