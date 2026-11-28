# 관련 연구·모델 정리 (2026-11-28 기준)

수치는 각 모델 카드나 벤치마크 카드에 적힌 값(제작자 측정)입니다. 라이선스·공개일·크기는 Hugging Face API로 확인했습니다.

## 소형 문서 모델은 어떻게 학습되나

2026년 상위 모델의 공통 패턴은 세 단계입니다.
1. **대량의 자동 생성 정답으로 사전학습**
2. **소량의 어려운 샘플로 SFT**
3. **검증 가능한 보상으로 강화학습(GRPO)**: 표 TEDS, 글자 편집거리, 단위 테스트를 보상으로 쓴다.

| 모델 | 크기 | 핵심 | 라이선스 |
|---|---|---|---|
| PaddleOCR-VL 1.6 | 0.96B | 사전학습 1,680만 → SFT 730만 → GRPO 4.9만 | Apache-2.0 |
| MinerU2.5-Pro | 1.2B | 세 모델이 서로 다르게 답한 어려운 샘플을 골라 보강 | Apache-2.0 |
| olmOCR 2 | 7B | 합성 2,186쪽·단위 테스트 3만 개로 RL, olmOCR-Bench 78.5 → 82.4 | Apache-2.0 |
| LightOnOCR-3 | 0.8B / 4B | 대형 모델 증류 + 단위 테스트 RL | Apache-2.0 |

## 한국어 문서 모델 현황

| 모델 | 크기 | 라이선스 | 한국어 성능 |
|---|---|---|---|
| WigtnOCR-2B | 2.1B | Apache-2.0 | 자동 생성 정답 2,667쪽으로 학습 |
| KDL-Frontier-Parser-nano-v2 | 1.29B | AGPL-3.0 | KoOCR-Bench v2 0.819 |
| PepperOCR-VL | 4.5B | AGPL-3.0 | KoOCR-Bench v2 0.810 |
| VARCO-VISION-2.0-OCR | 2.1B | CC-BY-NC | — |

- 허용적 라이선스이면서 한국어를 잘 읽는 소형 모델이 없습니다.
- 정확한 정답으로 만든 한국어 문서 학습셋도 공개된 것을 찾지 못했습니다.

## 공개 한국어 벤치마크

- **KoOCR-Bench v2.0c**: 1,070쪽, 평가 전용.
  - 종합 점수 가중치: 표 0.50, 글자 0.20, 손글씨 0.20, 읽기 순서 0.10.
  - 상용 API 최고가 0.92대입니다. 모든 엔진의 항목별 최고값만 모아도 0.93입니다.
  - 공개 소형 모델 최고는 PaddleOCR-VL-1.6의 0.851입니다.
- **KDoc-OCRBench-V2**: 공공 PDF 849쪽, 단위 테스트 56,197개(주석 CC-BY-4.0).
  - 표 통과율은 최고 58.1%입니다.
  - 읽기 순서·차트·수식 테스트는 없습니다.

공개 벤치마크로는 다단 읽기 순서, 차트 → 표, 그림 설명을 재지 않습니다. 이 연구는 이 세 가지를 재는 평가셋을 함께 만듭니다.

## 기반 모델 후보 (2~4B, 2026-11)

| 모델 | 공개 | 크기 | 라이선스 | 비고 |
|---|---|---|---|---|
| **Qwen3.5-4B** | 2026-02 | 4.66B | Apache-2.0 | 소형 중 문서 점수 최고(OmniDocBench v1.5 86.2). 선택 |
| Qwen3.5-2B | 2026-02 | 2.27B | Apache-2.0 | 속도용 대안 |
| LightOnOCR-3-4B | 2026-10 | 4.54B | Apache-2.0 | 같은 구조에 문서 학습이 되어 있음. 한국어는 미확인 |
| Gemma 4 E4B | 2026-03 | 실효 4.5B | Apache-2.0 | 노트북 실행 도구는 좋으나 문서 파싱이 약함 |
| North-Micro-Vision | 2026-08 | 2.48B | Apache-2.0 | 한국어 명시. 다만 도구가 얇음 |

## 주요 출처

- https://huggingface.co/Qwen/Qwen3.5-4B
- https://huggingface.co/PaddlePaddle/PaddleOCR-VL-1.6
- https://arxiv.org/abs/2510.19817
- https://huggingface.co/datasets/schift-io/koocr-bench-v2
- https://huggingface.co/datasets/ONTHEIT/KDoc-OCRBench-V2
- https://huggingface.co/Wigtn/Qwen3-VL-2B-WigtnOCR
