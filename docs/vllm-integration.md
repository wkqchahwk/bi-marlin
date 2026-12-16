# vLLM integration

How to run vLLM with BI-Marlin replacing the FP8 linear path, what the patch does, and how to debug it when something does not apply.

## Requirements and version caveat

- Standard BI-Marlin requirements (Python ≥ 3.10, PyTorch 2.x with CUDA, `nvcc`, SM75+ GPU) — see the Requirements table in the [README](../README.md).
- **Pin and test against your vLLM version.** The patch hooks vLLM-internal methods (`Fp8LinearMethod.process_weights_after_loading` and `Fp8LinearMethod.apply`), which are not a stable public API and can change between vLLM releases. The research end-to-end run (Qwen3-0.6B-FP8) validated the mechanism on **vLLM 0.35.0** (recovered from the research archive's e2e log under `kaggle/output_e2e/`, which records `vllm preinstalled 0.35.0`; the exact PyTorch/CUDA patch versions were not recorded there). Treat 0.35.0 as the tested version and any other release as *to be verified on your pinned version*, ideally with the needle test in [results.md](results.md) before relying on invariance in production.
- The model must use FP8 linear layers (`Fp8LinearMethod`). The patch packs each layer for an activation dtype resolved per layer (explicit `act_dtype` > model-config dtype recorded on the method > bias dtype > torch default > FP16) and intercepts matching activations; the measured v1 e2e setup was FP16 (see fallback behavior below).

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
2. **`apply` (wrap).** At forward time, if the layer has packed weights and the activation dtype matches the dtype the layer was packed for, the wrapper returns `apply_adaptive_virtual(x, packed)` (bias is already inside the pack; a runtime bias that was not captured at pack time is never silently dropped — see the fallback table). Otherwise it delegates to the original upstream `apply` (or raises, in strict mode).

**Block-quant scale expansion.** For block-quantized checkpoints BI-Marlin consumes the block scales as group-128 scales shaped `(K/128, N)`. vLLM allocates `weight_scale_inv` in the canonical layout `(ceil(N/block_n), ceil(K/block_k))` (verified against vLLM 0.35.0) and records the block size on the method/layer metadata (`weight_block_size`); the patch expands from that canonical layout (expand along `N`, then transpose). Shape is never used to guess orientation: for square layers — where the two possible layouts are shape-indistinguishable — the canonical layout always wins, because guessing wrong would silently mis-scale every output channel while invariance checks still pass. Only 128×128 blocks are supported; other block sizes fail packing (stock fallback, or load abort in strict mode). Non-block (per-tensor weight scale) layers are packed with `group_size=-1`.

**Options.** `patch_vllm_fp8_linear(act_dtype=None, strict=False)`: `act_dtype=None` auto-detects per layer (precedence above); `strict=True` fails closed (a pack failure aborts model loading; a runtime dtype/bias mismatch raises instead of falling back). After loading, call `verify_bi_packed()` (optionally `verify_bi_packed(expected_layers=N)`): it raises unless every FP8 layer seen by the patched loader was packed, turning silent per-layer fallbacks into a loud startup failure. The per-session counters `BI_SEEN_COUNT`/`BI_PACKED_COUNT` (one-element lists, reset on each successful patch) back that check.

## Fallback behavior

The patch is deliberately fail-soft per layer; a layer that cannot use BI-Marlin simply runs the stock upstream path:

| Situation | Behavior |
|---|---|
| Packing fails for a layer (exception during `prepare_fp8_marlin`) | Packed weights are discarded for that layer; stock path is used and model load continues. Watch for the "pack failed … falling back" log line. **With `strict=True` the load aborts instead.** |
| No packed weights on the layer | Stock upstream `apply`. |
| Activation dtype differs from the dtype the layer was packed for | **Stock path** (warning logged once per layer). With auto-detection the pack dtype follows the model config, so a mismatch means the model actually runs a different dtype than configured; pass `act_dtype=` explicitly if you know better. The measured v1 e2e setup was FP16. **With `strict=True` this raises `RuntimeError`.** |
| `apply()` receives a bias that was not captured at pack time | **Stock path**, so the bias is not silently dropped. **With `strict=True` this raises `RuntimeError`.** |
| Patch applied after model load, or workers are separate processes (multiprocessing on) | Patch never sees the layers; everything runs stock. See troubleshooting. |

`unpatch_vllm_fp8_linear()` (see [api.md](api.md)) restores the original upstream methods. Otherwise, restarting the process in a fresh interpreter is the simplest way to drop the patch.

## Troubleshooting

- **No "BI packed" lines / packed count is 0 at load.**
  Check, in order: (1) `patch_vllm_fp8_linear()` was called *before* `LLM(...)` construction; (2) `VLLM_ENABLE_V1_MULTIPROCESSING=0` was set before importing vLLM (a separate-process worker will not inherit the monkeypatch); (3) the model actually loads `Fp8LinearMethod` layers (a non-FP8 checkpoint has nothing to patch); (4) your vLLM version still exposes `process_weights_after_loading`/`apply` with the expected signatures.
- **Verify the patched-layer count.** The patch logs/counters each successfully packed layer. For the measured Qwen3-0.6B-FP8 run the count was **112/112** FP8 layers. Your model's count will differ — the check is simply *packed count == number of FP8 linear layers*; anything less means some layers silently fell back (look for packing-failure log lines). `verify_bi_packed()` automates exactly this check and raises on any shortfall.
- **Tokens differ alone vs batched despite the patch.**
  Confirm `VLLM_BATCH_INVARIANT=1` was set in the *serving* process environment (not just the shell that launched an unrelated client), that activations are FP16 end-to-end, and that the checkpoint's activation scheme is not dynamic per-tensor (which no GEMM can make invariant — see [design.md](design.md)). Also remember the patch covers only FP8 linears: attention/norm determinism comes from upstream's batch-invariant mode, so a mismatch can also originate outside the GEMM.
- **BF16 model shows no speedup / no invariance gain.** Check the load-time `packed … act_dtype=` log lines: if the layers were packed for FP16, auto-detection did not see a BF16 model config (or an explicit `act_dtype=torch.float16` was passed). Pass `act_dtype=torch.bfloat16` on an SM80+ build to force BF16 packing (kernel-level BF16 is validated; the BF16 *patch* path was not part of the measured e2e setup), or use the kernel-level BF16 API directly ([api.md](api.md)).
- **First forward is slow.** The CUDA extension is JIT-built on first use; that is a one-time compile cost, not a per-request cost.
- **Upstream upgrade broke the patch.** Internal vLLM APIs move. Re-check the two hooked method signatures against your new vLLM version, then re-run a needle/invariance check before trusting outputs.

## Relation to upstream `VLLM_BATCH_INVARIANT=1`

Upstream batch invariance is a *system* property: deterministic attention and norms, fixed-config matmuls where supported, fixed-order collectives — and, for FP8, a fallback that dequantizes weights to BF16 per call for kernel families (Marlin, on SM75/SM80 without FP8 tensor cores) that upstream does not classify as invariant. BI-Marlin fills exactly that FP8-linear hole with a fixed-schedule Marlin variant, and leaves the rest of the system to upstream. Setting `VLLM_BATCH_INVARIANT=1` without the patch still helps the non-GEMM parts; setting the patch without the env var gives you an invariant GEMM inside an otherwise batch-dependent stack. You want both.
