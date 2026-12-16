> Archived research notes (2026-12-15), copied from the original research archive for provenance. References to old paths (src/, kaggle/, scripts/) are historical and may not resolve in this repository.

---

# 계획 재검토 및 성능 문제 구조화

## 0. 문제의 재정의 (2026-12-15 pivot)

불변 커널이 없는 것이 문제가 아닙니다. **있지만 느립니다.**

- vLLM upstream에 `VLLM_BATCH_INVARIANT=1` 모드(beta)가 이미 배포돼 있습니다.
- 보고 수치들 (문맥이 다르므로 직접 합산하면 안 됨):
  - Thinking Machines Qwen3-8B 서빙: 기본 26s → 무최적화 결정적 55s → attention 개선 42s
    (개선 후에도 약 +61% 시간). <https://thinkingmachines.ai/blog/defeating-nondeterminism-in-llm-inference/>
  - vLLM BF16 decode batch=32: stock BI 처리량 손실 58–63% 보고.
    동일 보고에서 cuBLAS 라우팅(Hopper/Blackwell 한정) 시 손실 ~0–6%,
    generic M-bucket config 적용 시 8–30%로 축소. (이슈 #65569, RFC #67275)
  - FP8 CUTLASS BI 경로 도입 PR: 기존 BI main 대비 E2E latency 28.9% 개선.
    즉 그 이전 FP8 BI 경로는 역양자화 fallback이 대부분이었습니다. (PR #40408)
- MXFP8에서는 Marlin/FlashInfer CuTe-DSL 커널의 비불변성이 보고됐고,
  불변인 것은 Emulation/Humming뿐입니다. (PR #67806 보고, H100/B300 실측)

**과제**: 비트 일치를 깨지 않고, BI-off 기본 경로와의 처리량 격차를
레짐별 예산(`OVERHEAD_BUDGET.md`) 안으로 좁히는 것.

## 1. 기존 검토에서 확정된 6가지 전제 오류 (요약 유지)

1. Kulisch 폭: FP32는 554비트 + log₂K (2048–4096비트는 FP64 쪽 수치).
   BF16 535비트, FP16 93비트로 dtype 의존성이 큽니다.
2. "CSA 트리로 동일 속도"는 A100에서 성립하지 않습니다. CSA는 명령어가 아니고
   MMA는 내부 누적을 노출하지 않습니다. A100 Kulisch는 CUDA 코어 에뮬레이션
   (19.5 TFLOPS급)으로 BF16 tensor core(312 TFLOPS)의 ~1/16입니다.
3. EFT/Dot2는 정확도를 높이지 불변성을 보장하지 않습니다 (오차 누적기 자체가
   순서 덧셈). FP16 작업정밀도에서 반례를 시뮬레이션으로 확인한 바 있습니다.
4. 방법 3의 조건은 "고정 트리"만이 아닙니다. 커널 선택이 M에 의존 금지
   (autotune/휴리스틱 금지), MMA 형상 고정, 고정 개수 아닌 고정 크기 분할,
   Stream-K 금지, 에필로그 고정까지 필요합니다. 실측상 손실 0%가 아닙니다.
5. RNS는 부동소수점에 직접 적용되지 않습니다. Ozaki 스케일링/슬라이싱 전제 +
   절단 오차·동적 범위·INT32 오버플로 상계가 필요하고 GEMM이 p(p+1)/2개로
   폭증합니다. 스케일링은 전역 max가 아닌 행/열별이어야 합니다.
6. GEMM 하나를 고쳐도 전체가 결정적이 되지 않습니다 (RMSNorm, attention,
   MoE, all-reduce). vLLM upstream이 이 범위 상당 부분을 이미 흡수했습니다.

## 2. 방법별 판정 (자기-비트일치 결정 반영)

| 방법 | 판정 | 사유 |
|---|---|---|
| 1 Kulisch | 연구/오라클 전용 | 자기-비트일치에 정확합 불요. 단 FP8 E4M3는 INT64 정확합 가능(검증됨) → §4 참조 |
| 2 EFT/Dot2 | 제외 | 불변성 보장 없음, 항당 비용 큼 |
| 3 정적 분할 | **주 경로** (upstream 구현이 이미 존재) | 고정 config로 per-row K-축소 순서 고정. 최적화 여지는 §3 |
| 3b 고정 크기 K-블록 부분합 + 고정 병합 | **최적화 후보** | split-K 병렬성과 불변성을 동시에. 부분합 트래픽이 비용 |
| 4 RNS/Ozaki | 연구 트랙 | 자기-비트일치 기준에서는 정당화 약함. 정확합 INT64 대안과 비교 대상으로만 유지 |

## 3. 느린 이유 구조화 → 최적화 레버

느림의 원인은 하나로 단정할 수 없고, Phase 0 프로파일링이 가려야 합니다.
후보 메커니즘과 대응 레버:

### 3.1 FP8 직접 경로를 못 타서 BF16 역양자화로 떨어짐 (가장 큰 후보)

- upstream 판정 함수 `fp8_scaled_mm_is_batch_invariant(kernel)`:
  CUTLASS/Triton FP8 커널 + (static scale 또는 per-tensor가 아닌 scale)일 때만
  불변 인정. **동적 per-tensor activation scale은 amax가 배치 전체라
  GEMM이 고정돼도 레이어가 불변 아님** (upstream 테스트가 100배 filler로 이를 증명).
- 불변 인정이 안 되면 FP8 weight를 BF16으로 역양자화해 일반 linear로 실행합니다.
  비용: weight 트래픽 2배(FP8 1B → BF16 2B), 역양자화 커널, BF16 GEMM 사용.
- 레버: ① 체크포인트 activation scheme을 per-token 동적/per-token
  block으로 (정확도 재검증 필요), ② static scale로 고정, ③ 해당 GPU에서
  CUTLASS FP8 BI config를 타는지 확인. SM80(A100)에는 FP8 tensor core가 없어
  이 경로는 원천 불가 → §3.4.

### 3.2 고정 config의 패딩·파형(quantization) 손실

- M에 무관한 고정 config(예: CUTLASS FP8 BI의 M64 고정)는 decode의 작은 M에서
  타일 패딩 낭비를 만듭니다. 전체 M=9인 decode에서도 64행 단위 실행이면 낭비가 큽니다.
- 레버: **M-bucket config** — 단, bucket별 config가 per-row 축소 순서를
  보존한다는 것을 증명/테스트할 때만 허용. upstream BF16 tuned table과
  generic M-bucket RFC(#67275)가 이 방향이며 decode 손실 62%→8–30% 보고가 있습니다.
- 주의: "config가 M을 따라 변해도 된다"는 BF16 tuned table의 전제는
  K-축소 순서가 config 간에 동일하다는upstream의 검증에 기대는 것입니다.
  우리 커스텀 커널에서는 T1 테스트로 config 경계(M=16/17, 64/65 등)를 반드시 뚫습니다.

### 3.3 CUDA graph / torch.compile 포기 비용

- 일부 BI 경로는 compile을 끄고 breakable CUDA graph를 쓰는 등 실행 오버헤드가 큽니다.
  decode의 작은 커널에서는 FLOPS가 아니라 런치/동기화 오버헤드가 지배적일 수 있습니다.
- 레버: M-bucket별 cudagraph 캡처 고정 (패딩 행 포함), graph break 지점 제거.

### 3.4 skinny GEMM(decode 전용) 없음

- decode M≤16에서는 weight streaming bound입니다. 큰 타일 config는
  SM을 못 채웁니다. upstream에도 SM12x용 FP8 skinny GEMM PR이 별도로 있습니다.
- 레버: skinny 경로 추가 — **단, skinny 커널의 K-축소 순서가 대형 config와
  비트 단위로 동일해야** 교차 M 불변성이 성립합니다. 속도를 위해 축소 순서를
  바꾸면 M=8 결과와 M=9 결과가 달라집니다. 이 제약이 skinny 최적화의 핵심 설계 조건입니다.

### 3.5 방법 3b: 고정 크기 K-블록 부분합

- K를 고정 크기 블록으로 나눠 부분합을 만들고 고정 순서로 병합하면
  split-K로 SM을 채우면서도 불변성을 유지합니다. Stream-K의
  "고정된 개수 분할"을 "고정 크기 분할"로 바꾸는 것이 핵심입니다.
- 비용: 부분합 메모리/병합 커널. decode(K 큰 층) vs prefill에서 손익이 갈립니다.

### 3.6 Attention / Norm / 집단통신

- GEMM이 빨라져도 attention split-KV, RMSNorm 축소, all-reduce가 남아 있으면
  e2e는 그대로 느립니다. upstream BI가 이들을 다루지만 속도는 별개 문제입니다.
  Phase 0 프로파일에서 층별 비중을 먼저 봅니다.

## 4. FP8 E4M3 INT64 정확합 (연구 트랙, 조건부)

검증된 사실: E4M3fn pre-scale 핵심합은 INT64 정확합 가능 (`scripts/fp8_width_check.py`).
정확합이면 **어떤 분할/autotune을 해도 결과가 같으므로** split-K·Stream-K·
M-bucket 자유를 전부 되찾을 수 있습니다. 이것이 유일하게 "속도 제한을 푸는" 방법입니다.

단, 관문이 큽니다:

- INT64 연산 처리량: GPU마다 CUDA 코어 INT64 속도가 낮습니다. 실측 없이는 불가 판정.
- scale 적용 순서: 블록 양자화면 블록별 partial에 scale을 곱해 고정 순서로
  병합해야 합니다 (이 병합은 FP32라 순서 고정 필요, 정확합은 블록 내부까지).
- per-token scale은 행 독립이라 무방. per-tensor 동적 scale은 정확합과
  무관하게 여전히 비불변 (scale 자체가 배치 의존) → §3.1이 선행.
- Hopper 이상에서 FP8 tensor core CUTLASS BI가 이미 있으면 그쪽이 이길 가능성이 높습니다.
  INT64 전략은 FP8 tensor core가 없는 GPU(A100 등)나 MXFP8 Emulation 대체재로서의
  비교 대상으로 둡니다.

## 5. 결론

1. 자체 커널은 Phase 0에서 "어느 경로가 느린가"를 확정한 뒤에만 착수합니다.
2. 우선순위: ① FP8 직접 BI 경로 진입(scale scheme 정리) → ② 증명된 M-bucket/
   skinny config → ③ 방법 3b 고정 크기 split-K → ④ INT64 정확합 연구 비교.
3. 모든 최적화 후보는 `TEST_SPEC.md` T1의 config-경계 테스트를 통과해야 채택됩니다.

## 6. A100 + decode: 왜 50–70%가 되고, 왜 100%가 가능한가 (2026-12-15 확정 조건)

### 6.1 A100에서 FP8의 실용 고속 경로는 Marlin W8A16

- A100(SM80)에는 FP8 tensor core가 없습니다. BF16 tensor core는 312 TFLOPS(dense).
- vLLM은 FP8 체크포인트를 SM80에서 weight-only FP8로 실행합니다:
  가중치는 FP8로 유지해 1바이트/파라미터로 읽고, 활성화는 BF16이며,
  역양자화는 커널 안에서 수행됩니다 (Marlin). 동시성 스윕 벤치에서
  "실용 고속 커널"의 실체가 이것입니다.

### 6.2 불변 경로의 주범 후보: 호출마다 역양자화

upstream `Fp8LinearMethod.apply()`의 BI 분기(block quant가 아닐 때):

- 선택된 FP8 커널이 BI로 인정되지 않으면(#6.1의 Marlin은 `fp8_scaled_mm_is_batch_invariant`
  판정에서 False) **매 forward마다** `weight.to(bf16) * scale`로 새 BF16
  텐서를 만들고 `F.linear`을 실행합니다.
- 파라미터당 트래픽: FP8 읽기 1B + BF16 쓰기 2B + BF16 GEMM 읽기 2B = 5B
  (콜드 기준). 캐시 적중 시에도 BF16 읽기 2B 이상 + 변환 연산 + 커널 런치
  3개(변환/스케일/linear)/층이 남습니다. 이론 하한은 고속 경로의 20–50%이고,
  실측 전제 50–70%와 정합적입니다. (정확한 경로는 Phase 0 디스패치 감사로 확정)

### 6.3 decode는 대역폭 bound → parity의 물리적 근거

계산 (A100 40GB 공칭 1555 GB/s 기준; 실제 달성 대역폭은 Phase 0에서 측정):

- 4096×4096 층: FP8 16.8MB → 10.8µs, BF16 33.6MB → 21.6µs, 콜드 역양자화
  5B/파라미터 → 53.9µs.
- 파라미터 10억 개당 FP8 스트리밍 하한 0.64ms/step.
- decode의 연산량은 배치 M이 작을 때 weight 바이트에 비례하므로,
  두 커널 모두 **DRAM 대역폭을 포화시키는가**가 속도를 결정합니다.
  불변 커널이 FP8 1바이트를 직접 읽고(역양자화 융합) 대역폭을 포화하면
  고속 커널과 같은 천장에 닿습니다. 이게 "100% 이상" 목표가 허상이 아닌 이유입니다.

주의: 동시성이 커지면(M이 수백) 연산 bound 성분이 커져 고정 config의
손실이 다시 나타날 수 있습니다. 그래서 parity는 동시성 스윕의 각 지점에서
판정합니다(D7). 낮은 동시성에서만 맞는 커널은 합격이 아닙니다.

### 6.4 최적화 사다리 (위에서부터 검증)

1. **디스패치 확인** — BI-on이 실제로 역양자화 fallback인지, Humming이
   BI 자격으로 선택되는지, block quant인지. Colab A100에서 로그로 확정.
2. **역양자화 캐싱** — 로드 시점에 BF16 가중치를 한 번만 전개해 캐시하면
   호출당 변환/할당/런치가 사라집니다. 단 트래픽은 여전히 2B/파라미터라
   parity에는 못 닿을 수 있습니다. 중간 이정표로만 취급.
3. **Humming BI 경로** — upstream은 Humming에 자체 BI 준수를 인정합니다.
   A100에서 설치·선택·속도·T1을 먼저 시험합니다. 공짜로 parity에 닿으면 종료.
4. **고정 config Marlin** — Marlin의 config 선택(M tile 등)을 M에 무관하게
   고정하고 atomic split-K를 끄면, 같은 커널 코어를 쓰면서 불변성을 얻을
   가능성이 있습니다.upstream의 보수적 분류(Marlin=False)를 실측으로 반증해야 합니다.
5. **커스텀 skinny 융합 커널(방법 3b)** — FP8→BF16 역양자화를 레지스터에서
   수행하는 A100 전용 decode 커널. 설계 제약:
   - BF16 MMA(`m16n8k16`)의 k 스텝 순서는 명시적 명령어 순서로 고정하고,
     Triton `tl.dot` 같은 추상화는 타일 형상에 따라 축소 트리가 달라질 수 있어
     교차-config 비트 일치를 신뢰하지 않습니다.
   - split-K는 고정 크기 블록(고정 개수 아님) + 고정 순서 병합. partial 버퍼 사용,
     atomic 금지.
   - M-bucket별 타일 크기 변경은 MMA k-순서가 동일함을 T1 경계 테스트로 입증할 때만 허용.

### 6.5 이 단계에서 하지 않는 것

- INT64 정확합은 decode 대동시성에서 연산 bound가 될 위험이 있어
  1–4단계가 실패할 때만 재평가합니다.
- prefill 최적화는 범위 외입니다.
