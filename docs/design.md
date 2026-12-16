# Design: fixed-schedule Marlin for batch invariance

This document explains *why* BI-Marlin is built the way it is: a vendored Marlin W8A16 kernel whose host-side schedule is fixed, with atomics off and an FP32 reduction. The decisions summarized here were recorded during the original research; the full log is archived in [research/DECISIONS.md](research/DECISIONS.md) (D8–D11 in particular), and the numbers cited below come from [results.md](results.md).

## 1. The accuracy criterion: self-bitwise-identity

BI-Marlin does not try to produce the "exactly rounded" true result, nor to match the batch-invariant-off (stock) kernel bitwise. The criterion is **self-consistency**: the same row of activations must produce a bitwise-identical output row regardless of batch size `M`, the row's position in the batch, or what other rows accompany it.

That criterion is what makes the *fixed schedule* approach ("method 3") sufficient:

- No exact (Kulisch/Ozaki-style) accumulation is required. A fixed FP32 accumulation order is enough, because every row always traverses the same order.
- Conversely, a *smaller* numerical error is not evidence of invariance. Only a fixed reduction order is.
- Fixing the schedule means giving up schedule freedom as the price: no autotuning by `M`, no `M`-dependent tile/config switches — unless two configs are *proven* bitwise-equivalent (see §4 on `fb2`/`fb4`).

The full condition for method 3 is stricter than "fixed tree": kernel selection must not depend on `M`, MMA shapes must be fixed, partitioning must be of **fixed size** (not fixed count), Stream-K-style work stealing is out, and the epilogue must be fixed. BI-Marlin's design follows each point.

## 2. The Marlin partitioning problem

Upstream Marlin is fast, but its host code picks the threadblock configuration — and how `K` is partitioned across blocks — from the runtime problem size. In the Marlin template, the K-partitioning depends on

```
parallel = prob_m / m_block_size
```

i.e. on how many blocks the `M` dimension fills. Once `parallel > 1`, a row's accumulation is split across blocks differently than at smaller `M`, so the same row reduces in a different order and the output bits change.

This is not hypothetical; it was measured on the stock kernel shape:

- `fb1` (16-row blocks): single-launch invariance already breaks at `M >= 32`.
- `fb4` (64-row blocks): single-launch invariance breaks at `M >= 128`.

Any configuration whose launch can cross into `parallel > 1` therefore cannot be used directly for a batch-invariant path. Both solutions below keep every row's accumulation inside the `parallel=1` regime (or its exact equivalent).

## 3. Two solutions

### Solution A — fixed-size row chunking (`parallel=1` regime)

Split the activation rows into fixed-size chunks of `fixed_m_blocks * 16` rows (32 rows for `fb2`, 64 for `fb4`; the last chunk may be partial) and launch the kernel once per chunk. Every launch then has `prob_m <= m_block_size`, which forces `parallel = 1` regardless of the total `M`, so the per-row K-reduction order is independent of batch size and position.

- Invariance: measured 0 mismatches across shapes and `M` (needle sweep).
- Cost: weights are re-read per chunk, and multiple launches add overhead at large `M`.
- Implemented as `apply_adaptive` / `apply_chunked_cpp` (the chunk loop lives in the C++ binding for the production path).

### Solution B — virtual-parallel `P0=1` (recommended)

Instead of launching per chunk from Python/C++, the kernel itself groups the row chunks internally (`virtual parallel`), and the partitioning is pinned to a *virtual* `parallel = P0 = 1`, chosen from shape/SM count only — never from the runtime `M`. One launch then covers all rows while replaying exactly the `parallel=1` schedule of Solution A.

- Invariance: ALL PASS, including the `fb2 == fb4` equivalence (see §4).
- `P0 > 1` was tried and **rejected**: at small `M` the slice bijection breaks and boundary-tile results come out wrong (EXP15); deeper diagnostics showed the difference is not confined to boundary tiles — `P0=2` vs `P0=1` outputs differ at ULP level across *all* tiles, i.e. the grouping itself depends on `actual_parallel` (EXP20), and the effect reproduces with a fresh workspace, so it is not lock-reuse contamination (EXP18).

```mermaid
flowchart TD
    X["Activations x with shape (M, K)"]
    CHUNK["Chunked path<br/>fixed-size row chunks, one launch per chunk<br/>parallel=1 regime in every launch"]
    VIRT["Virtual-parallel path P0=1<br/>row chunks grouped inside the kernel<br/>prob_m-independent slice partitioning, one launch"]
    TILE["Same thread tile for fb=2 and fb=4<br/>thread_k=64, thread_n=256"]
    RED["Fixed-order FP32 global reduction<br/>atomics off"]
    Y["Same output for a given row<br/>across M, position and filler"]
    X --> CHUNK
    X --> VIRT
    CHUNK --> TILE
    VIRT --> TILE
    TILE --> RED
    RED --> Y
```

This diagram is also shipped as [../assets/diagrams/virtual-parallel.mmd](../assets/diagrams/virtual-parallel.mmd).

## 4. Why `fb2 == fb4` bitwise (and why the adaptive switch is safe)

`apply_adaptive` / `apply_adaptive_virtual` switch between `fb=2` (32-row chunks) at `M <= 32` and `fb=4` (64-row chunks) above that, with group-scaled weights always on `fb=2` (see [api.md](api.md)). A config switch keyed on `M` would normally be exactly the kind of `M`-dependence batch invariance forbids.

It is safe here for a measured reason: `fb=2` and `fb=4` instantiate the **same threadblock tile** (`thread_k=64`, `thread_n=256`, 256 threads) and both run in the same `parallel=1` regime; only the host-side row chunking differs. Across all tested shapes and `M` (including `M=1, 37, 100, 256, 511`), `fb2c32` and `fb4c64` outputs are bitwise identical (`torch.equal`). The switch therefore changes performance, not results.

This equivalence is a property of the current kernel configuration, verified by test. If the tile config ever changes, the adaptive wrappers must not be used until the equivalence is re-verified.

## 5. Why atomics are off and FP32 reduction is required

Two related constraints, both measured rather than assumed:

- **Atomics off.** Atomic split-K addition makes the accumulation order a race outcome — the opposite of a fixed schedule. BI-Marlin disables atomics and combines partial sums through a fixed-order global reduction.
- **`use_fp32_reduce` must be on.** In the Marlin binding, the FP16-reduction path is coupled to atomics. Forcing atomics off together with `use_fp32_reduce=False` **deadlocks** (measured; the binding rejects the combination explicitly). A later attempt to store partial sums in FP16 with atomics off (EXP24) reproduced the hang deterministically — first call never returns.

So: atomics off **and** FP32 partial reduction is the only supported combination. It is also the right one semantically: the fixed-order FP32 merge is what preserves bitwise identity across chunk/thread configurations.

## 6. Stages policy: a performance config, not an ordering input

Marlin's pipeline `stages` parameter (how many software-pipelining stages the main loop uses) is set per architecture in the host code (Turing: 2; Ampere and later: 4, so that SM80+ builds use the deeper pipeline). `stages` is a *throughput* knob: it changes how work is prefetched, not the order in which a row's K-accumulation happens. Invariance tests on real A100 hardware confirmed that changing `stages` does not change outputs — the accumulation order is determined by the tile shape and the `parallel=1` partitioning, both of which are fixed.

In method-3 terms: `stages` belongs to the fixed *configuration* of a build (per architecture), never to a runtime `M`-dependent choice.

## 7. Rejected alternatives

Each row below was implemented (or prototyped) and measured; the full record is DECISIONS D11 in [research/DECISIONS.md](research/DECISIONS.md). Numbers are parity vs auto Marlin unless stated otherwise.

| Alternative | One-line verdict |
|---|---|
| Triton from-scratch prototype | Correct and invariant, but ~10 GB/s effective bandwidth (4% of the measured 242 GB/s copy ceiling) — far from decode parity; abandoned in favor of vendoring Marlin. |
| part1-only template patch (split-K removed, single launch) | Invariant, but 0.46–0.78x at small `M` (and still <1 in places at `M>=256`) — too slow. |
| Concurrent streams for chunks | Invariant, but measured *slower* (0.74–0.85x). |
| CUDA graphs | Graph capture did not close the gap (graphed ratio 0.73–0.91x): launch overhead was not the cause. |
| Fixed iters (`iters=k_tiles/2`, EXP19) | Improved one shape, worsened `M=512`, and produced **wrong results** where `part2 > gridDim` (slice bijection/coverage collapse); reverted. |
| `(64,128,128)` tile config (EXP22) | Correct and invariant, but slower than `fb4` virtual everywhere (0.72–0.78x at `M=256`); kept behind a gate, not the default. |
| Mode2 + `P0=2` (EXP23) | Slower than mode1 on shapes where it stayed correct, and NaN + invariance failure on the `part2 > gridDim` shape; gated off. |
| FP16 partial reduction (EXP24) | With atomics forced off, reproducibly deadlocks on the first call; the binding rejects it. |
| Virtual-parallel `P0>1` (EXP15/18/20) | Breaks the slice bijection at small `M` (boundary-tile errors); diagnostics show the grouping itself depends on `actual_parallel`. Only `P0=1` is invariant. |

The common thread: every rejected option either broke the fixed reduction order (correctness/invariance failure) or kept invariance but paid more than the fixed schedule costs. The remaining large-`M` gap (see [results.md](results.md)) is the price of the fixed schedule itself — auto Marlin's `M`-dependent K-partitioning is simply a better schedule at large `M`, and no invariant variant tried so far recovers it.
