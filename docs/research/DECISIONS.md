> Archived research notes (2026-12-15), copied from the original research archive for provenance. References to old paths (src/, kaggle/, scripts/) are historical and may not resolve in this repository.

---

# 결정 로그 (Decisions)

## D1. 서빙 스택 = vLLM (확정, 2026-12-15)

함의:

- 자체 스테이크가 아니라 **vLLM 레이어 경계**가 삽입 지점입니다. 커널 작업 전에
  upstream `VLLM_BATCH_INVARIANT=1` (beta, 추적 이슈 #27433) 평가가 선행조건입니다.
- upstream이 다루는 범위: 결정적 attention/RMSNorm, 고정 config matmul,
  CUTLASS FP8 고정 config, tensor-parallel all-reduce 고정 순서 등. 우리가
  GEMM만 고쳐도 전체가 결정적이 되지 않는다는 이전 지적은 vLLM이 이미
  상당 부분 흡수했습니다. 남은 구멍은 Phase 0에서 확인합니다.
- vLLM 버전을 고정하지 않으면 커널 선택·오버헤드 수치가 버전마다 달라집니다.
  배포 기준 커밋을 Phase 0에서 명시하고, 이후 upstream 변경은 회귀 테스트로 추적합니다.

## D2. 정확도 기준 = 자기 자신과의 비트 일치 (확정, 2026-12-15)

요구: 동일 행/토큰이 배치 크기, 배치 내 위치, 다른 요청의 유무,
chunked-prefill 경계와 무관하게 **bitwise identical** 출력.
요구하지 않는 것: 실수 참값에 대한 정확한 반올림(correct rounding),
또는 BI-off 기본 경로와의 비트 일치.

함의:

- Kulisch/EFT/Ozaki 같은 정확합(exact accumulation) 기법은 **필요조건이 아닙니다**.
  고정된 순서의 FP32 누적이면 됩니다. 방법 3이 주 경로인 이유입니다.
- 정확 오라클(exact oracle)은 프로덕션 기준이 아니라 진단 도구로 강등됩니다
  (`TEST_SPEC.md`의 T6 참조: 누적 오류가 재앙적이지 않은지만 봅니다).
- BI-on 출력이 BI-off 출력과 마지막 비트에서 다를 수 있습니다. 수용 여부는
  비트가 아니라 모델 품질 지표(예: spot eval)로 판정합니다.
- 역으로, 기준이 자기-비트일치이므로 "오차가 더 작다"는 사실은 불변성의 증거가
  아닙니다. 순서가 고정됐는지가 유일한 증거입니다.

## D3. 모델 dtype = "8fp" (잠정 해석, Gate G0에서 확정)

해석: **FP8**. vLLM의 FP8 경로는 `torch._scaled_mm` 제약상 사실상
**float8_e4m3fn** 입력이 표준입니다. 그러나 다음 구분이 결과를 완전히 바꾸므로
체크포인트 확정 전에는 어떤 경로 설계도 잠정입니다.

| FP8 변형 | 불변성 관점 |
|---|---|
| E4M3fn, per-token 동적 scale | scale이 행별로 독립 → upstream CUTLASS/Triton FP8이 원칙적으로 불변 |
| E4M3fn, static per-tensor scale | scale 고정 → 불변 가능 |
| E4M3fn, **동적 per-tensor scale** | scale = 배치 전체 amax → **행 출력이 다른 행에 의존. GEMM이 아무리 고정돼도 레이어가 불변 아님** |
| Block quant (예: 128×128) | scale이 블록별 고정/행독립 → 불변 가능 (block partial 병합 순서 고정 필요) |
| MXFP8 (E4M3 + E8M0 block-32) | 별도 커널군. Marlin/FlashInfer 경로의 비불변성 보고 존재 (Emulation/Humming은 불변 보고) |

산술 메모 (검증 완료, `scripts/fp8_width_check.py`):

- E4M3fn의 모든 유한값은 2⁻⁹의 정수배 (최대 229,376). 따라서 pre-scale 핵심
  GEMM의 정확합은 K=16384에서 ~50비트, K=65536에서 ~52비트로 INT64에 들어갑니다.
- E5M2는 2⁻¹⁶ 배수, 최대 정수 ~2³¹·⁸이라 정확합이 ~74비트로 INT64 초과.
- 자기-비트일치 기준에서는 이 정확합이 필요 없으므로 연구 트랙 메모로만 둡니다.
  정확합을 쓰면 split-K/autotune 자유를 되찾을 수 있다는 점이 유일한 유인이며,
  INT64 CUDA 코어 처리량이 관건입니다 (특히 FP8 tensor core가 없는 GPU에서).

## D4. 오버헤드 예산 (decode는 D7로 대체, prefill은 미정)

`OVERHEAD_BUDGET.md` 참조. 초기 Tier 안은 보류하고, decode 목표는 D7의
parity 기준으로 확정했습니다. prefill 예산은 이번 단계에서 정하지 않습니다.

## D5. GPU = Google Colab A100 (확정, 2026-12-15)

함의:

- A100은 SM80(108 SM)이며 **FP8 tensor core가 없습니다.** FP8 MMA 경로는
  원천 불가하고, vLLM의 실용 고속 경로는 **Marlin W8A16(weight-only FP8,
  activation BF16)** 입니다. BF16 tensor core는 312 TFLOPS(dense).
- Colab A100은 세션에 따라 SXM4-40GB 또는 80GB(high-mem)일 수 있습니다.
  대역폭 공칭치는 각각 1555 / 최대 2039 GB/s(SXM) 수준이나, 실제 달성치는
  Phase 0 마이크로벤치로 측정해 기록합니다. 공칭치로 목표를 계산하지 않습니다.
- Colab 세션은 휘발성입니다. 환경 스펙, 로그, 벤치 결과 JSON을 세션 종료 전에
  파일로 남기는 절차를 Phase 0에 명시합니다.
- 클라우드 공유/가변 클럭 환경을 감안해 성능 합격 판정은 반복 측정 중앙값으로 합니다.

## D5b. Kaggle 실측 환경 (2026-12-15, MCP 프로브 증거)

- `NvidiaTeslaA100` 및 `NvidiaL4` shape로 노트북을 실행했으나 둘 다
  **Tesla T4 x2 (SM75, 40 SM, 15.6GB/장)** 로 대체 실행됐습니다.
  이 계정에서는 A100 shape 자격이 없습니다.
- 따라서 1차 검증 GPU는 T4이며, 커널은 FP16(SM75)과 BF16(SM80+)을
  모두 지원하는 이식형으로 설계합니다. A100 검증은 후속 과제입니다.
- T4 실측 copy 대역폭 약 242 GB/s (프로브, 읽기+쓰기 합산).

## D8. 구현 방식 = 고정 config Marlin + 고정 크기 청크 (2026-12-15, 실측 확정)

- Triton 자체 커널은 실효 ~10 GB/s로 한계가 명확해 폐기하고, 기존 고속 커널인
  Marlin을 vendoring해 호스트 config 선택만 고정으로 교체했습니다
  (`src/bi_marlin/`).
- 핵심 발견: Marlin 템플릿의 K-분할(partitioning)은
  `parallel = prob_m / m_block_size`에 의존합니다. 청크 크기를
  m_block_size 이하로 고정하면 모든 런치가 parallel=1 영역에 들어가
  행별 누적 순서가 M과 무관해집니다 (실측: fb1은 M≥32, fb4는 M≥128에서
  단일 런치 불변성이 깨지고, 고정 청크에서는 전 구간 통과).
- fb=2(청크32)와 fb=4(청크64)는 thread tile이 동일해 **비트 단위로 동일 출력**
  임을 실측 확인했습니다 (전 형상·M에서 `torch.equal`). 따라서
  `apply_adaptive`(M≤32: fb2, M>32: fb4) 전환도 불변성을 유지합니다.

## D9. v1 범위 제한 (2026-12-15)

- FP16 activation만 지원합니다 (Turing 제약과 동일). BF16(SM80+)은 후속.
- `use_fp32_reduce=False` 경로는 atomic과 묶여 있고 atomic 강제 해제와 함께
  쓰면 데드락이 발생함을 실측했습니다. 바인딩에서 명시적으로 거부합니다.
- group-128 스케일은 fb=2로만 제공합니다 (fb=4/group8 인스턴스화가 nvcc에서
  누락됨). per-channel 스케일은 fb=1/2/4 모두 지원합니다.
- stages는 전 아키텍처 2로 통일했습니다 (고정 config의 일부).

## D10. 실측 parity 성적 (2026-12-15, Kaggle T4, 동일 세션 교대 측정)

- adaptive fb2/fb4: M=1..128 전 형상에서 auto Marlin 대비 **≥0.99** (대부분 1.0–1.4).
- M=256: 0.86–0.99, M=512: 0.81–0.91 (세션 간 편차 포함). 이 구간 격차는
  단일 런치 스케줄링(auto의 parallel split-K)과의 차이입니다.
- 정확도: FP32 참조 대비 상대오차 ≤4.5e-3 (전 형상). 불변성: needle 스윕 전 통과.

## D11. 시도한 대안과 기각 사유 (2026-12-15)

- **part1-only 템플릿 패치**(split-K 제거, 단일 런치 불변): 불변성은 성립하나
  소형 M에서 0.46–0.78x로 느려 기각. M≥256에서도 11008 형상은 0.87–0.99x.
- **동시 스트림 청크 실행**: 불변성은 성립하나 오히려 느림 (0.74–0.85x). 기각.
- **CUDA graph**: 격차를 메우지 못함 (graphed ratio 0.73–0.91). 런치 오버헤드가
  원인이 아니었습니다.
- **BF16/SM80**: 인스턴스화·selector·바인딩을 추가하고 sm_80 크로스컴파일로
  심볼 11종을 검증했으며, 실행 테스트 `src/test_bi_marlin_bf16.py`를 준비했습니다
  (T4에서는 SKIP으로 정상 종료 확인). **Vast.ai A100-PCIE-40GB에서 실행 검증
  완료 (BF16 ALL PASS, 2026-12-16).** Kaggle 계정에서는 A100/L4/H100 shape가
  모두 Tesla T4 x2로 대체 실행됨을 프로브로 확인했습니다.
- **SM80 stages**: 마린 호스트의 pipeline stages를 아키텍처별로 설정합니다
  (Turing 2, Ampere+ 4). stages는 누적 순서에 영향을 주지 않음을 A100
  불변성 테스트로 확인했습니다. 단 A100 대형 M parity는 T4보다 낮습니다
  (auto의 stages=4 + 108 SM 스케줄링 이점).
- **C++ 청크 루프**(`marlin_gemm_chunked`): 파이썬 청크와 비트 동일함을
  확인했고 M≥256에서 수 % 개선했으나 격차는 잔존 (0.87–0.96x).
- **고정 iters 패치(EXP19, 기각)**: iters=k_tiles/2로 slice_count=2 강제 시
  N=4096에서 M=256은 개선됐으나 M=512는 악화했고, part2>gridDim인 N=11008에서는
  slice bijection 붕괴로 오답이 발생해 되돌렸습니다 (복원 후 ALL PASS 확인).
  근본 원인: 블록 배정은 flat range [bx*iters,(bx+1)*iters)를 덮도록 설계돼
  `gridDim*iters >= part2*k_tiles` 용량 조건이 필수이며, slice_count=2 고정과
  이 조건은 part2<=gridDim/2인 형상에서만 동시에 성립합니다. 형상만으로
  결정되는 P0로는 이 조건을 모든 형상에 만족시킬 수 없습니다.
- **(64,128,128) 타일 config(fixed=6, EXP22, 기각)**: 정확도·불변성은
  성립했으나 fb4 virtual보다 전 구간 느렸습니다 (M=256: 0.72–0.78x).
  게이트 뒤에 보존하고 기본 경로는 사용하지 않습니다.
- **Mode2+P0=2 (EXP23, 기각)**: 고정 slice 경계 + round 배정에 P0=2를 결합하면
  N=4096에서는 불변성이 성립하나 전 구간 mode1보다 느렸고, N=11008에서는
  정확도 NaN + 불변성 실패가 발생했습니다 (part2>gridDim 형상에서 lock/C_tmp
  슬롯 프로토콜 붕괴로 추정). 게이트 뒤에 보존합니다.
- **Segment 수(S) 트레이드오프 분석**: slice_count를 고정하면 occupancy와
  global-reduce 트래픽이 상충합니다. S=2는 블록 32/40만 활성화되고, S=5는
  점유율은 높지만 부분합 트래픽이 늘어 mode1(가변 slice_count≈3)보다 불리합니다.
  S=5 segment 명시 배정까지 구현해 측정할 가치가 없는 것으로 판단했습니다.
- **FP16 partial reduction (EXP24, 기각)**: global-reduce 부분합을 FP16으로
  저장해 트래픽을 줄이는 경로는 atomic 강제 해제와 결합 시 재현성 있게
  교착(첫 호출 무한 대기)이 발생합니다. 바인딩에서 명시적으로 거부합니다.
- **Round-based 고정-slice 스케줄링(mode2, EXP21, 기각)**: iters=k_tiles/2 +
  라운드 로빈 flat 배정 + 명시적 lock 슬롯(tile% (gridDim/2))으로 bijection을
  복원해 정확도·불변성은 확보했으나 mode1보다 전 구간 느렸습니다
  (M=256: 0.71–0.84x vs mode1 0.92–0.99x). 기본 경로로 채택하지 않고
  `virtual_parallel=2` 게이트 뒤에 보존합니다.
- **Virtual-parallel 템플릿 패치 (채택, P0=1)**: 커널 내부에서 row-chunk
  그룹을 루프로 처리하고 partitioning을 가상 parallel=P0=1로 고정해
  단일 런치로도 불변성을 확보했습니다. P0>1은 작은 M에서 slice bijection이
  깨져 경계 타일 결과가 틀리는 것을 실측 확인해 폐기했습니다 (EXP15).
  EXP20 진단에서 P0=2 vs P0=1 출력 차이가 전 타일에 걸쳐 ULP 수준으로
  균일하게 나타나는 것을 확인했습니다 (경계 타일 국한이 아닌 grouping 자체가
  actual_parallel에 의존). fresh workspace에서도 재현돼 lock 재사용 오염이
  원인 아님을 확인했습니다 (EXP18).
  채택 후 M=256: 0.97–1.01x, M=512: 0.90–0.94x (auto 대비).

## D6. 주 레짐 = decode (확정, 2026-12-15)

- 속도 목표와 최적화는 decode 경로에 집중합니다. prefill은 불변성 테스트
  범위에는 두되 parity 목표는 적용하지 않습니다.
- decode는 M(배치 토큰 수)이 작아 weight streaming bound입니다.
  이 물리가 parity 목표의 근거입니다 (`PLAN_REVIEW.md` §6).

## D7. 속도 목표 = 고속 커널 대비 ≥100% (확정, 2026-12-15)

- 현재 전제: 실용 고속 커널 대비 불변 커널 decode 속도가 **50–70%** 수준.
  이 수치는 사용자 보고이며, Phase 0에서 동일 환경 재현이 선행조건입니다.
- 목표: 동일 모델/GPU/설정에서 불변 decode 처리량이 BI-off 최적 디스패치의
  **100% 이상** (동시성 스윕의 각 지점에서 판정, 한 지점만 골라 합격시키지 않음).
- <100%면 정확도가 맞아도 목표 미달입니다. 측정 잡음을 이용한 합격 주장 금지:
  반복 측정 중앙값과 원본 로그를 남깁니다.
