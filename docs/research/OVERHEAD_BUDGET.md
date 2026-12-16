> Archived research notes (2026-12-15), copied from the original research archive for provenance. References to old paths (src/, kaggle/, scripts/) are historical and may not resolve in this repository.

---

# 오버헤드 예산 (decode 확정 / prefill 미정)

## 확정 목표: decode parity ≥100% (D7)

- 대상: Colab A100, vLLM, FP8 모델, decode 레짐.
- 기준선 A: 동일 환경의 BI-off 실용 고속 디스패치 (A100에서는 통상 Marlin W8A16).
- 합격: 동시성 스윕(예: 1/8/16/32/64/128)의 **각 지점**에서
  불변 decode output tok/s ≥ 기준선의 100% (반복 중앙값). TPOT도 함께 보고합니다.
- 현재 전제값 50–70%는 Phase 0에서 재현합니다. 재현 안 되면 전제부터 수정합니다.
- prefill: parity 목표 없음. 불변성(T3/T4)만 요구하고 속도는 보고만 합니다.

## 왜 아직 숫자를 못 박지 않는가

보고된 손실 범위는 경로에 따라 0%에서 60%를 넘나듭니다 (§PLAN_REVIEW 0).
기준선(BI-off 최고속) 대비인지, stock BI 대비인지에 따라 같은 커널이
"28.9% 개선"이기도 하고 "아직 30% 손실"이기도 합니다. 목표 GPU/체크포인트에서
stock BI를 실측하기 전에 예산을 정하면 허상입니다.

## 측정 정의 (예산의 단위)

기준선은 두 개를 병기합니다.

- **A = BI-off 기본 경로** (제품 예산은 이 경로 대비)
- **B = stock `VLLM_BATCH_INVARIANT=1`** (자체 커널 착수 정당화는 이 대비)

레짐별 지표:

| 레짐 | 조건 | 지표 |
|---|---|---|
| Decode | 동시성 1/8/32/64/128/256, 출력 스윕 | output tok/s, TPOT p50/p99 |
| Prefill | 입력 1k/4k/16k, chunk 스윕 | TTFT, input tok/s |
| Mixed | chunked prefill on 서빙 | goodput(SLO 충족률), e2e latency |

부가 비용도 예산에 포함합니다:

- 메모리: 역양자화 fallback 시 weight가 BF16으로 전개되면 KV cache 여력이 줄고
  간접 처리량 손실이 생깁니다. "커널 시간만 빠름"은 통과가 아닙니다.
- 웜업/캡처 비용, cudagraph bucket 수에 따른 메모리.

## 보류된 Tier 안 (decode 목표 확정으로 대체됨, 배경 기록용)

아래 Tier는 D7 이전의 논의안이었습니다. decode 합격 기준으로는 사용하지 않습니다.

| Tier | decode TPOT 손실 (A 대비) | prefill TTFT 손실 | 성격 |
|---|---|---|---|
| S strict | ≤5% | ≤5% | BI를 공짜처럼 쓰려는 경우. stock이 이미 이 안에 있으면 자체 커널 불요 |
| **M moderate (잠정 작업 가설)** | **≤15%** | **≤10%** | upstream generic M-bucket 보고(8–30%)의 하한 쪽. 현실적 목표선 |
| L loose | ≤40% | ≤35% | 재현성 우선(RL/검증) 용도 상한. 이 이상이면 도입 자체를 재논의 |

게이트 규칙 (확정 목표 기준):

1. stock BI(B)가 지점별로 parity(T8)를 달성하면 → **자체 커널 없음, stock 채택**으로 종료.
2. parity 미달이면 → §PLAN_REVIEW 6.4 사다리로 프로토타입합니다.
3. 프로토타입이 parity에 못 미치면 → 목표 완화 또는 보장 범위 축소(동시성 상한 등)를
   결정하는 에스컬레이션. 조용히 느린 커널을 배포하지 않습니다.

## 남은 결정 입력

- 주 레짐은 decode로 확정됨(D6). prefill 예산은 필요해지면 별도 확정합니다.
- GPU 희소성 비용: Colab 세션 비용이 곧 실험 예산입니다. 측정 횟수를 반복
  중앙값에 필요한 최소 수준으로 설계합니다.
