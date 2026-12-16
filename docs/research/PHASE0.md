> Archived research notes (2026-12-15), copied from the original research archive for provenance. References to old paths (src/, kaggle/, scripts/) are historical and may not resolve in this repository.

---

# Phase 0: 베이스라인 재현 및 환경 고정 (GPU 대상 머신 실행)

목적: 자체 커널 착수 전에 stock BI의 ① 불변성 통과 여부와 ② 느린 정도를
대상 체크포인트+GPU에서 확정합니다. 현재 개발 머신은 CPU 전용 환경
(Windows, torch CPU, GPU 없음)이라 이 단계는 GPU 머신에서 실행합니다.

## Colab A100 실행 주의 (확정 환경)

- 런타임: A100 선택. 세션 시작 시 `nvidia-smi`의 정확한 이름(SXM4-40GB /
  80GB high-mem 등)과 SM(8.0)을 결과 파일에 기록합니다. SKU가 바뀌면
  대역폭 천장이 달라지므로 결과를 SKU와 함께 묶습니다.
- Colab은 휘발성입니다: 설치→실험→결과 파일(`/content/result.json` 등)까지를
  한 세션에서 끝내고, 필요하면 Drive에 복사합니다. 세션 종료 후 재현은
  설치 셀부터 다시 실행합니다 (버전을 파일에 고정).
- 달성 대역폭 마이크로벤치(큰 텐서 복사/합산)를 먼저 돌려 공칭치(1555 GB/s 등)
  대신 실측 천장을 roofline 계산에 사용합니다.
- decode 중심 측정: `vllm bench latency`(고정 배치/입출력 길이) 또는
  `bench serve`(동시성 스윕) 중 하나로 BI on/off를 동일 조건에서 반복하고
  중앙값을 취합니다. 조건(입/출력 길이, 동시성, max/num batched tokens)을
  결과에 함께 저장합니다. 측정 대상은 오직 decode 지표(output tok/s, TPOT)로 한정합니다.

## 0.1 환경 캡처

```bash
nvidia-smi
python -c "import torch; print(torch.__version__, torch.cuda.is_available()); print(torch.cuda.get_device_capability())"
pip show vllm torch
```

기록 항목: GPU 모델/SM, 드라이버, CUDA, vLLM 버전(가능하면 커밋 해시),
체크포인트명, quantization config 원문(weight_block_size, activation_scheme,
scale scheme), 출력 dtype.

**Gate G0**: 위 항목이 갖춰지기 전에는 "8fp" 해석을 확정하지 않습니다.
특히 activation scheme이 per-tensor 동적인지 여부가 1순위 확인 사항입니다.

## 0.2 stock on/off 종단 비교 (T5 방식)

동일 프롬프트 집합, greedy, seed 고정:

```bash
# BI off
vllm serve <MODEL>
# BI on
VLLM_BATCH_INVARIANT=1 vllm serve <MODEL>
```

단독 실행 vs 동시 실행(다른 요청 섞기)에서 토큰/logprob 비트 일치 검사.

## 0.3 디스패치 감사 (T0)

서버 로그에서 층별 linear 커널 선택을 수집합니다. 확인 질문:

- FP8 직접 경로(CUTLASS/Triton FP8 BI)인가, BF16 역양자화 fallback인가?
- 어떤 activation scheme이 실제로 선택됐는가 (per-tensor 동적이면 T2 실패 예상)?
- compile/graph 경로 (캐처, breakable cudagraph 사용 여부).

## 0.4 FP8 층 단위 needle 테스트 (T1/T2)

upstream의 `tests/v1/determinism/test_cutlass_batch_invariance.py` 패턴을
대상 모델의 실제 (N,K) 형상에 적용합니다. needle 1행 + 100배 filler,
앞/뒤 배치, M 스윕(boundary ±1 포함). CPU 참조 구현은
`scripts/reference_fixed_partition.py`의 검증을 먼저 통과시킵니다.

## 0.5 성능 실측 (T7/T8, decode 중심)

동일 세션에서 BI off(고속 기준선)와 BI on을 반복 측정합니다.

```bash
vllm bench latency --model <MODEL> --quantization fp8 \
  --input-len 1024 --output-len 128 --batch-size 8   # BI on/off 양쪽, 반복 후 중앙값
```

동시성 스윕 지점(사전 선언: 1/8/16/32/64/128)으로 확장해 지점별 비율표를 만듭니다.
커널 프로파일러로 dequant/GEMM/attention/norm 시간 비중을 나눠 기록합니다.
느림이 GEMM 자체인지, 호출당 역양자화 fallback인지,
런치 오버헤드인지 여기서 갈립니다.

## 0.6 Go/No-Go 판정

| 결과 | 판정 |
|---|---|
| stock BI가 T1/T5 통과 + decode parity(T8) 달성 | 자체 커널 불요. stock 채택 |
| stock BI 통과하나 parity 미달 (전제 50–70% 재현) | §PLAN_REVIEW 6.4 사다리 순서대로 최적화 착수 |
| stock BI 불통과 (scale scheme 등) | scheme/config 정리 먼저. 커널은 그다음 |
| stock BI 불통과 (커널 자체 비불변) | 해당 층 커스텀 커널 착수. 곧바로 T1 게이트 적용 |

산출물: 환경 로그, T1/T2/T5 결과표, 성능표(A/B 대비), 게이트 판정 1페이지.
