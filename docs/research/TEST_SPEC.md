> Archived research notes (2026-12-15), copied from the original research archive for provenance. References to old paths (src/, kaggle/, scripts/) are historical and may not resolve in this repository.

---

# 테스트 명세 (Test Spec)

1차 기준: **자기 자신과의 비트 일치** (결정 D2).
정확 오라클은 진단용이며 합격 기준이 아닙니다.

## T0 디스패치 감사 (환경 고정)

- vLLM 버전/커밋, GPU(SM), 드라이버, dtype, quantization config를 로그에 고정.
- 실행 시점에 선택되는 linear 커널(CUTLASS FP8 BI / Triton / BF16 dequant fallback /
  Marlin 등)과 config를 층별로 기록. "느린 이유" 판정은 이 기록 없이는 불가.
- autotune이 첫 실행에서 config를 바꾸는지 (warm/cold) 확인.

## T1 GEMM needle/filler 비트 일치

- needle 행 1개를 만들고, filler 행(무작위 + 100배 스케일 변형)과 결합해
  앞/뒤/중간 위치에 배치. 각 배치에서의 needle 행 출력이 bitwise identical인지 검사.
- M 스윕: 1, 2, 15, 16, 17, 31, 32, 33, 63, 64, 65, 127, 128, 129, 256, 257, 2048
  (타일/bucket 경계를 반드시 포함).
- 형상: 실제 모델의 모든 linear 층 (N, K) 실측 형상 + 대표 소형 형상.
- 100배 filler는 per-tensor 동적 scale 의존성을 드러냅니다 (upstream 테스트 방식).
- 합격: 불일치 0건. 크기 무관하게 1개라도 틀리면 실패.

## T2 Activation scale 독립성

- per-token 동적 / static / block / per-tensor 동적 각 scheme에서 T1 재실행.
- per-tensor 동적은 **설계상 실패가 예상**되며, 이 경우 결론은 "커널 수정"이 아니라
  scheme 변경(§PLAN_REVIEW 3.1)입니다. 실패를 통과로 둔갑시키지 않습니다.

## T3 Norm/Attention/Softmax

- RMSNorm 행 단위 비트 일치 (행 위치/배치 크기 변화).
- Attention: prefill/decode, KV split 경계, chunked prefill 경계에서
  동일 쿼리 행의 출력 비트 일치. online softmax의 split 크기는 고정 크기여야 합니다.

## T4 Chunk 경계

- 동일 프롬프트를 chunk 크기 (예: 512/1024/전량)로 달리 쪼개 prefill했을 때
  완료 후 각 토큰 representation/logprob 비트 일치.

## T5 종단 서빙

- greedy(temperature=0) + seed 고정으로, 단독 요청 vs 동시 요청 집합에서
  생성 토큰과 반환 logprob(top-k 포함)가 bitwise identical.
- 요청 순서 permute, 동시성 스윕(1..256)으로 반복.
- 합격: 불일치 0건.

## T6 정확도 진단 (합격 기준 아님)

- FP8 E4M3 핵심합에 대해서는 INT64 정확 오라클을 CPU에서 계산해
  BI 출력과의 ULP 차이를 보고합니다. 목적은 누적 오류가 재앙적인지 탐지.
- BI-on vs BI-off 모델 품질 spot eval (벤치마크 소집합). 비트 비교 아님.

## T7 성능 (OVERHEAD_BUDGET 프로토콜 참조)

- decode: 동시성 스윕에서 output tok/s, TPOT p50/p99.
- prefill: 입력 길이 스윕에서 TTFT, input tok/s.
- 커널 시간 프로파일로 층별 비중 기록 (fallback dequant 존재 여부 포함).

## T8 Decode parity (D7 합격 기준)

- 기준선: 동일 Colab A100 세션, 동일 모델/조건의 BI-off 최적 디스패치.
- 판정: 동시성 스윕(1/8/16/32/64/128 등 사전 선언한 지점 전부)에서
  불변 경로 output tok/s의 반복 중앙값 ≥ 기준선의 100%.
- 한 지점만 통과해서는 합격이 아니며, 지점별 비율표를 그대로 보고합니다.
- prefill 속도는 T8 대상이 아닙니다 (보고만).

## 증명 의무 체크리스트 (커스텀 커널 채택 시)

모든 방법에 대해: per-row 축소 순서가 (a) 배치 크기에, (b) 행 위치에,
(c) 선택된 config에, (d) chunk 경계에 의존하지 않음을 T1/T3/T4로 입증.
config가 M을 따라 변하는 경우 그 경계값 ±1에서 T1을 반드시 실행합니다.
