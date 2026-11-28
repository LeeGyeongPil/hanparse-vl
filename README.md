# hanparse-vl — 한국어 문서 인식 모델 연구

> **English summary** — hanparse-vl is an open research project to fine-tune one small vision-language model (Qwen3.5-4B, Apache-2.0) that reads Korean document page images and writes structured text: tables as HTML with merged cells, the right reading order for 2–3 column pages, chart data as tables, and separable Korean descriptions of figures and tables. Training labels come from Korean public-sector documents published as both HWPX and PDF: the HWPX gives exact structure (via [hwpdown](https://github.com/LeeGyeongPil/hwpdown)) and the PDF gives the page image. This repo holds the data pipeline, the scorer and an open research log. Status: research in progress, no model released yet. See [README.en.md](README.en.md).

한국어 문서 쪽 이미지를 넣으면, 다음을 담은 구조화 텍스트를 내는 **작은 모델 하나**를 만드는 공개 연구입니다.

- 병합 칸까지 살린 HTML 표
- 2·3단 문서의 올바른 읽기 순서
- 차트 수치 표
- 그림·표에 대한 한국어 설명

기반 모델은 Qwen3.5-4B(Apache-2.0)입니다. 연구 과정과 실패까지 이 레포에 그대로 남깁니다.

> **상태:** 연구 진행 중이며, 아직 공개 모델은 없습니다. 진행 기록은 [research/LOG.md](research/LOG.md)에 있습니다.

## 왜 만드나

- 한국어를 잘 읽는 소형 문서 모델은 대부분 사용 조건이 붙어 있습니다(비상업·AGPL·자체 라이선스).
- 허용적 라이선스 모델은 학습 데이터가 적습니다.
- 한국어 문서에서 가장 약한 곳은 **병합 칸이 있는 표**입니다. 공개 한국어 벤치마크에서 표 통과율은 최고 58%대입니다.
- 공공기관 문서는 같은 내용이 **HWPX와 PDF로 함께** 공개되는 경우가 많습니다.
  - HWPX에서는 표 구조(rowspan/colspan)를 정확히 뽑을 수 있습니다.
  - PDF는 실제로 보이는 쪽 이미지입니다.
  - 둘을 짝지으면 사람이 라벨을 달지 않아도 **정확한 정답이 있는 학습 데이터**가 생깁니다.

## 목표

| 지표 | 대상 | 목표 |
|---|---|---|
| 글자 정확도(1−CER) | 자체 평가셋(공공 인쇄·스캔 문서) | 0.95 이상 |
| 표 구조+내용(TEDS) | 같은 평가셋 | 0.95 이상 |
| 읽기 순서(2·3단 포함) | 같은 평가셋 | 0.95 이상 |
| 차트 → 표 수치 일치 | 공공 통계로 직접 그린 차트 | 0.95 이상 |
| 그림·표 설명의 사실 정확도 | 설명 200건 | 0.95 이상 |
| 공개 벤치마크(KoOCR-Bench v2) 종합 | 공개 비교 | 0.90 이상 |

## 지금까지의 결과

<!-- RESULTS:START -->
![원본 Qwen3.5-4B 기준선: 글자 0.878, 표 TEDS 전체 0.162, 실제 데이터 표 0.502](docs/images/baseline.ko.png)

*그림 1. 학습 전 원본 모델의 점수. 점선은 목표 0.95.*

| 단계 | 내용 | 결과 |
|---|---|---|
| 데이터 파일럿 | 공공 보도자료 HWPX+PDF 49쌍 정렬 | 블록 배정 99.5%, 정밀도(상자 안 글자 일치) 문단 95.8%·표 90.3% |
| 원본 기준선 | Qwen3.5-4B(Q8, 학습 전), 깨끗한 쪽 50장 | 글자 1−CER **0.878**, 표 TEDS **0.162** (실제 데이터 표만 보면 0.502), 쪽당 42초(M3 16GB) |

기준선에서 원본 모델의 약점이 드러났습니다.
- 표를 지시와 달리 Markdown으로 내서 병합 칸 구조가 사라집니다.
- 반복 루프에 빠지는 쪽이 있습니다.
- 사람 이름을 잘못 읽는 오류가 있습니다.

다음 단계는 정답 규칙 정비입니다. 표로 그린 레이아웃 상자와 실제 표를 구분합니다. 자세한 내용은 [research/experiments.md](research/experiments.md)에 있습니다.
<!-- RESULTS:END -->

## 따라 하기

```bash
git clone https://github.com/LeeGyeongPil/hanparse-vl && cd hanparse-vl
uv sync

# 1) 연구에 쓴 문서를 그대로 내려받기(공공누리 0·1유형 보도자료, 원본은 레포에 없음)
uv run python -m hanparse_vl.collect --manifest data/manifest.jsonl

# 2) HWPX 구조를 PDF 쪽 위치에 정렬하고, 정렬 정밀도 재기
uv run python -m hanparse_vl.align --viz 3

# 3) 쪽 단위 데이터셋 만들기(문서 단위 학습 8 : 검증 1 : 평가 1 고정 분할, 학습 정답 Markdown+HTML 표)
uv run python -m hanparse_vl.dataset

# 4) 평가 세트 만들기: 평가 분할 전체(이정표용) + 검증 분할의 고정 dev 60쪽(반복 실험용)
uv run python -m hanparse_vl.bench build-gt --split test
uv run python -m hanparse_vl.bench build-gt --split val --dev 60

# 5) 원본 모델 기준선(Ollama) → 채점
ollama pull qwen3.5:4b-q8_0
uv run python -m hanparse_vl.bench run --model qwen3.5:4b-q8_0 --set dev
uv run python -m hanparse_vl.bench score --model qwen3.5:4b-q8_0 --set dev

# 6) Apple Silicon 에서 LoRA 학습(MLX) → 실행 → 채점
uv sync --extra mlx
uv run python -m hanparse_vl.sft --out data/sft
uv run --extra mlx python -m mlx_vlm.train --model mlx-community/Qwen3.5-4B-4bit --data data/sft \
  --train-type lora --lora-rank 8 --lora-alpha 16 --learning-rate 1e-4 --batch-size 1 --iters 30 \
  --grad-checkpoint --max-seq-length 6144 --train-on-completions --output-path runs/lora
uv run --extra mlx python -m hanparse_vl.mlx_run --model mlx-community/Qwen3.5-4B-4bit --adapter runs/lora --tag lora --set dev
uv run python -m hanparse_vl.bench score --model mlx --tag lora --set dev
```

`--viz` 를 주면 `data/raw/<문서>/viz_p1.png` 에 정렬 상자가 그려집니다.

## 구성

| 경로 | 내용 |
|---|---|
| `hanparse_vl/collect.py` | 정책브리핑 보도자료에서 같은 이름의 HWPX+PDF 첨부 쌍 수집(요청 간 1초) |
| `hanparse_vl/align.py` | HWPX 블록(문단·표 칸)을 PDF 글자 좌표에 정렬. 유일 앵커 + 기대 위치 최근접, 정밀도 측정 |
| `hanparse_vl/dataset.py` | 깨끗한 쪽만 골라 쪽 이미지 + 학습 정답(`target_md`) + 채점 정답 생성, 문서 단위 고정 분할 |
| `hanparse_vl/bench.py` | 평가 세트(전체·층화 dev 표본) 생성, Ollama 실행, 채점(글자 1−CER, 표 TEDS, 읽기 순서 Kendall τ, 그림 블록 수) |
| `hanparse_vl/sft.py` | 데이터셋을 학습용 대화 형식(지시문 + 정답, 쪽 이미지)으로 내보내기 |
| `hanparse_vl/mlx_run.py` | MLX 로 모델(+LoRA 어댑터)을 평가 쪽마다 실행해 채점용 예측 파일 생성 |
| `data/manifest.jsonl` | 연구에 쓴 문서 목록(주소·라이선스 표기, 공공누리 0·1유형만). 원본 파일은 포함하지 않음 |
| `research/` | 연구 일지·실험 기록·관련 연구 정리 |

## 데이터와 라이선스

- **코드**: Apache-2.0.
- **원본 문서**: [대한민국 정책브리핑](https://www.korea.kr) 보도자료 첨부입니다.
  - 보도자료마다 공공누리 유형이 다릅니다. "텍스트에 한하여" 제0유형 또는 제1유형(출처표시)이 표시된 문서만 씁니다. 2~4유형과 미부착 문서는 받지 않습니다.
  - **사진·이미지 등은 별도 저작권**입니다. 그래서 이 레포는 원본 파일·쪽 이미지·정답 텍스트를 올리지 않습니다. 목록과 재현 스크립트만 둡니다.
- 학습한 모델과 데이터셋을 공개할 때의 범위는 연구 일지에 결정과 함께 기록합니다.

## 출처 표시

본 연구는 대한민국 정책브리핑(www.korea.kr)의 공공누리 제0·1유형 자료를 이용합니다. HWP/HWPX 해석에는 [hwpdown](https://github.com/LeeGyeongPil/hwpdown)을 씁니다.
