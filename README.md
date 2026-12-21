# hanparse-vl — 한국어 문서 인식 모델 연구

[![Hugging Face: hanparse-vl-4b-lora](https://img.shields.io/badge/Hugging%20Face-hanparse--vl--4b--lora-FFD21E?logo=huggingface&logoColor=000)](https://huggingface.co/LeeGyeongPil/hanparse-vl-4b-lora)

> **English summary** — hanparse-vl is an open research project to fine-tune one small vision-language model (Qwen3.5-4B, Apache-2.0) that reads Korean document page images and writes structured text: tables as HTML with merged cells, the right reading order for 2–3 column pages, chart data as tables, and separable Korean descriptions of figures and tables. Training labels come from Korean public-sector documents published as both HWPX and PDF: the HWPX gives exact structure (via [hwpdown](https://github.com/LeeGyeongPil/hwpdown)) and the PDF gives the page image. This repo holds the data pipeline, the scorer and an open research log. Status: training paused at E-027; the adapter is public on Hugging Face as [LeeGyeongPil/hanparse-vl-4b-lora](https://huggingface.co/LeeGyeongPil/hanparse-vl-4b-lora) (Apache-2.0, model card: [docs/model-card.md](docs/model-card.md)). See [README.en.md](README.en.md).

한국어 문서 쪽 이미지를 넣으면, 다음을 담은 구조화 텍스트를 내는 **작은 모델 하나**를 만드는 공개 연구입니다.

- 병합 칸까지 살린 HTML 표
- 2·3단 문서의 올바른 읽기 순서
- 차트 수치 표
- 그림·표에 대한 한국어 설명

기반 모델은 Qwen3.5-4B(Apache-2.0)입니다. 연구 과정과 실패까지 이 레포에 그대로 남깁니다.

> **상태:** E-027 에서 학습을 멈추고 어댑터를 공개했습니다(D-048). 허깅페이스: **[LeeGyeongPil/hanparse-vl-4b-lora](https://huggingface.co/LeeGyeongPil/hanparse-vl-4b-lora)**(Apache-2.0, 모델 카드 원본 [docs/model-card.md](docs/model-card.md)). 진행 기록은 [research/LOG.md](research/LOG.md)에 있습니다. 미세조정을 처음 보는 분은 [docs/fine-tuning-guide.md](docs/fine-tuning-guide.md)에서 전체 과정과 이유를 먼저 보세요.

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
| 공개 벤치마크(KoOCR-Bench v2) 종합, AI Hub 출처 쪽 제외 | 공개 비교(공식 전체 종합도 함께 적음) | 0.90 이상 |

KoOCR-Bench 안의 AI Hub 출처 쪽(손글씨 분야 일부)은 이 프로젝트가 AI Hub 자료를 쓰지 않아 학습으로 올릴 수 없으므로 목표에서 뺍니다(D-034).

## 지금까지의 결과

<!-- RESULTS:START -->
![새 환경 목표 지표 9개: 원본·E-024·E-027 점수와 목표선. E-027 은 dev 글자 0.992·읽기 순서 1.000·회의록 0.989/0.995·손글씨 0.992·차트 수치 0.966·차트 설명 사실 0.970 이 목표를 넘고, dev 표 TEDS 0.949·공개 벤치마크 0.890 이 목표선 바로 아래](docs/images/goal.ko.png)

*그림 1. 새 환경의 목표 지표(작은 세트 335쪽). 세로 막대가 목표(공개 벤치마크 0.90, 나머지 0.95)이고, 오른쪽 열은 E-027 값입니다(굵은 글씨는 목표를 넘음). E-024·E-027 은 D-039·D-041 실행 설정입니다. 큰 세트(평가 분할 272쪽·공개 벤치마크 238쪽) 값은 아래 새 환경 표에 있습니다. 그림은 `research/plot_goal.py` 로 그립니다.*

![dev 60쪽(보이는 테두리 기준 표 정답): 원본 글자 0.70·표 0.45, LoRA 300스텝 0.90·0.71, 혼합 600스텝 0.88·0.85, 표 합성 보강(E-014) 0.93·0.91](docs/images/results.ko.png)

*그림 2. 이전 환경(MLX)의 고정 dev 60쪽(표·그림·글 쪽 각 20) 점수. 표 정답은 PDF 에 실제로 그려진 테두리 기준(D-018)이고, 점선은 목표 0.95.*

| 단계 | 내용 | 결과 |
|---|---|---|
| 데이터 | 공공누리 0·1유형 보도자료 1,300건(HWPX+PDF) 정렬 | 블록 배정 99.7%, 정밀도 문단 97.9%·표 91.7% → 학습 2,415 / 검증 329 / 평가 309쪽 |
| 원본 기준선 | Qwen3.5-4B 4비트(MLX), dev 60쪽 | 글자 0.697, 표 TEDS 0.454, 쪽당 44초 |
| + 복잡한 표 합성 보강(E-014) | 완전한 HTML 표로 되돌리고 여러 줄 머리·병합 칸·넓은 통계표 합성 1,000쪽과 원그래프 200장을 더한 7,286쪽, 600스텝 | 글자 **0.932**, 글 쪽만 **0.982**, 표 TEDS **0.905**(22개 중 21개), 차트2 수치 0.890·설명 0.881, 공개 벤치마크 표본 종합 **0.823**(답 길이 상한 8,192 · AI Hub 출처 쪽 제외 0.873 · 일반 표 0.608 → 0.872. 상한 4,096 에서는 0.781) |
| + 보강 데이터 네 가지(E-016) | 긴 표·실제 관보 표·2단 문제지·인쇄 문서 사진을 두 번씩 더한 12,750줄(v8), E-014 에서 이어 600스텝 | 공개 벤치마크 표본 종합 **0.827**(AI Hub 출처 쪽 제외 0.872 · 통계청 넓은 표 0.664 → 0.749 · 읽기 순서 0.948 → **0.974**), dev 글자 0.911·표 TEDS 0.904, 차트2 수치 0.867·설명 0.826(차트를 덜 봐서 내림) |
| + 차트 보강(E-017) | 약한 종류의 새 차트 1,190장(절반은 값 표시 없음)을 더한 13,940줄(v9), E-016 에서 이어 600스텝 | 값 표시 없는 차트 0.775 → 0.830, 묶음 막대 0.839 → 0.907 이지만 차트2 전체는 수치 0.884·설명 0.813 으로 흔들림 안. 되풀이 멈춤이 343쪽 중 6쪽으로 늘어 dev 글자 0.869·표 0.838, 회의록 0.948 로 내림(그 쪽들을 빼면 E-016 과 같음). 공개 벤치마크 0.818. **버림** |
| + 낮은 학습률 이어 학습(E-019) | E-014 에서 v9 로 최고 학습률 2e-5 → 5e-6 으로 낮춰 이어 학습(E-018 을 300스텝에서 이어 마침) | 차트2 수치 0.896·설명 0.869, 공개 벤치마크 읽기 순서 0.977 이지만 빈 그림 블록을 되풀이하다 멈춘 쪽이 343쪽 중 8쪽이라 dev 글자 0.883·표 0.861, 공개 벤치마크 0.801(AI Hub 출처 쪽 제외 0.847). 그 쪽들을 빼면 dev 글자 0.940(E-014 0.928). **버림** |

합성 표로 dev 표와 일반 표가 크게 좋아졌고, 보강 데이터(E-016)로 넓은 표와 읽기 순서가 올랐습니다. 공개 벤치마크 점수는 답 길이 상한 8,192(공개 순위표와 같은 조건)로 잽니다. 아직 부족한 점은 다음과 같습니다.
- 목표로 삼는 공개 벤치마크 종합(AI Hub 출처 쪽 제외)은 0.847~0.873(E-014·E-016·E-017·E-019)으로 목표 0.90 에 못 미칩니다(D-034). 공식 종합은 0.801~0.827 입니다. 공식 종합에서 남은 몫의 대부분은 손글씨(0.67~0.70)와 표(0.805~0.865, 통계청 넓은 표 0.66~0.75)입니다. 손글씨는 AI Hub 출처 쪽을 빼면 0.92 안팎이라, 이 프로젝트가 쓰지 않는 AI Hub 자료로만 올릴 수 있는 몫은 목표에서 뺐습니다.
- 공개 벤치마크 표본 60쪽은 분야마다 5쪽이라, 종합의 표준오차가 약 0.03~0.05 입니다. 네 실행의 차이(0.026 이하)는 같은 쪽끼리 비교해도 이 안이라 가려낼 수 없습니다.
- 목표까지 남은 합은 E-014 가 0.219 로 여전히 가장 작습니다(E-016 0.320 · E-017 0.441 · E-019 0.344). E-014 에서 세 번 이어 학습했지만 겨냥한 곳이 오르는 만큼 다른 곳이 내렸고, 학습률을 낮춘 E-019 에서도 빈 그림 블록을 되풀이하다 멈추는 쪽이 늘었습니다(343쪽 중 E-014 2쪽 · E-017 6쪽 · E-019 8쪽). 그래서 E-014 계열의 이어 학습은 멈춥니다.
- 차트는 수치 0.867~0.896, 설명 사실 0.813~0.881 로 목표 0.95 와 거리가 가장 멉니다. 원그래프 수치(0.63~0.69)는 거의 움직이지 않습니다.
- 그림 속 글자(0.21~0.29)는 "어디까지가 그림인가"의 판단이 정답 규칙과 달라 낮게 머물러 있습니다.

**새 환경(E-020 부터).** 학습·평가를 NVIDIA RTX 5060 8GB GPU(WSL2, PyTorch·vLLM)로 옮겼습니다(D-036). 원천도 바꿔 행정안전부 보도자료 1,295건과 국회 회의록 205회의로 v9 와 같은 구성의 v10(13,501줄)을 만들었습니다(D-037). 평가 세트가 바뀌어 위 표의 점수와는 직접 비교하지 않고, 원본 모델(B0)도 같은 평가 경로(vLLM)로 재서 같은 쪽끼리 비교합니다.

| 지표(새 환경) | 원본(B0) | E-020 | E-024 | E-027 · [허깅페이스 공개](https://huggingface.co/LeeGyeongPil/hanparse-vl-4b-lora) | 목표 |
|---|---|---|---|---|---|
| dev 60쪽 글자 / 표 TEDS / 읽기 순서 | 0.706 / 0.424 / 1.000 | 0.987 / 0.931 / 1.000 | **0.994 / 0.950** / 1.000 | 0.992 / 0.949 / 1.000 | 0.95 |
| 평가 분할 272쪽 글자 / 표 TEDS(127개) | - | 0.972 / 0.930 | 0.983 / **0.9517** | **0.989** / 0.9496 | 0.95 |
| 회의록 39쪽 글자 / 읽기 순서 | 0.596 / 0.817 | **0.989 / 0.995** | 0.984 / 0.995 | **0.989 / 0.995** | 0.95 |
| 손글씨 60쪽 글자 | 0.828 | 0.987 | **0.994** | 0.992 | 0.95 |
| 차트2 116장 수치 / 설명 사실 | 0.563 / **0.985** | 0.956 / 0.951 | 0.965 / 0.960 | **0.966** / 0.970 | 0.95 |
| 공개 벤치마크 60쪽 종합(AI Hub 출처 쪽 제외) | 0.621 | 0.878 | 0.867 | **0.890** | 0.90 |
| 공개 벤치마크 238쪽 종합(AI Hub 출처 쪽 제외) | - | 0.846 | 0.871 | **0.879** | 0.90 |
| 되풀이 멈춤(작은 세트 335쪽 / 큰 세트 510쪽) | 24 / - | 3 / 7 | 1 / 1 | **0 / 0** | |
| 목표까지 남은 합(작은 세트 / 큰 세트) | 2.045 / - | 0.040 / 0.074 | 0.033 / 0.029 | **0.011 / 0.021** | 0 |

차트 설명 사실은 D-044 채점 규칙(값 표시 없는 차트에서 값 자체를 말한 숫자는 수치 채점과 같은 5%, 계산값은 0.5%)으로 잰 값이고, 예전 규칙으로는 원본 0.964 · E-020 0.907 · E-024 0.923 · E-027 0.928 입니다. E-024·E-027 은 D-039·D-041 실행 설정(이미지 화소 상한 4,000,000, 되풀이로 멈춘 쪽은 한 번 더 생성, 한 줄 안 되풀이도 감지)으로 잰 값입니다. 이 설정은 화소 상한을 넘는 공개 벤치마크·손글씨 쪽과 되풀이 쪽에만 영향을 주고, 원본·E-020 은 이전 설정입니다.

E-020 은 원본 Qwen3.5-4B 에서 4비트 QLoRA rank 16 으로 3,000스텝(약 3.6시간) 학습해 새 환경의 첫 기준이 됐습니다(D-037). 이어서 아직 안 본 쪽으로 6,000스텝(E-021, D-038)과 남은 쪽·줄 친 노트로 5,101스텝(E-023, D-040)을 더 학습해 학습 데이터 v10 을 한 바퀴 다 봤고, E-024 는 표가 있는 보도자료 쪽과 차트를 중심으로 낮은 학습률로 한 번 더 학습했습니다(D-041). E-024 에서 큰 세트 남은 합이 0.093 → 0.056 으로 줄어 새 기준이 됐고(평가 분할 표 TEDS 0.952, 공개 벤치마크 0.835 → 0.871), 같은 구성을 낮은 학습률로 한 번 더 돈 E-027 이 남은 합을 더 줄여(차이는 표준오차 안, 규칙대로) 지금의 기준입니다(D-045). 차트 설명 사실은 채점 규칙을 수치 채점과 맞춘 뒤(D-044) 목표를 넘었고, 큰 세트로 본 남은 지표는 공개 벤치마크 종합 0.879(목표 0.90)와 목표선 바로 아래의 평가 분할 표 TEDS 0.9496 입니다. 자세한 내용은 [research/experiments.md](research/experiments.md)에 있습니다.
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

# 3-1) (macOS) 그림 속 글자 가짜 정답 넣기
uv sync --extra ocr
uv run --extra ocr python -m hanparse_vl.figtext

# 3-2) 차트 → 표 데이터(평가 세트 data/bench/gt_chart.json 포함)
uv run --with matplotlib python -m hanparse_vl.charts

# 3-3) 2단 문서(국회 회의록)와 손글씨 합성(글꼴은 google/fonts 의 OFL 손글씨체를 data/fonts 에)
uv run python -m hanparse_vl.assembly --per-term 24
uv run python -m hanparse_vl.align --raw data/raw_asm
uv run python -m hanparse_vl.dataset --raw data/raw_asm --out data/ds_asm --span-check   # 쪽을 넘는 문단은 그 쪽에 보이는 부분만
uv run --with fonttools python -m hanparse_vl.handwriting --fonts data/fonts --out data/hw2   # 절반은 휴대폰 사진 모양

# 3-4) 여러 줄 머리·병합 칸 통계표 합성 쪽과 원그래프 추가(D-024), 학습 파일 v7
uv run python -m hanparse_vl.tablesynth --out data/tsyn --train 1000 --val 40
uv run --with matplotlib python -m hanparse_vl.charts --kind pie --synth 200 --val-synth 20 --out data/charts_pie
uv run python -m hanparse_vl.sft --ds data/ds_fx --extra data/ds_asm data/charts data/hw2 data/tsyn data/charts_pie --prompt v4 --out data/sft_v7

# 3-5) 긴 표·인쇄 문서 사진·실제 관보 표·2단 문제지(D-026~D-028), 학습 파일 v8(새 데이터는 두 번씩, D-029)
uv run python -m hanparse_vl.tablesynth --long --out data/tlong --train 800 --val 40
uv run python -m hanparse_vl.photoaug --src data/ds data/tsyn --out data/photo_print --train 600 --val 40
uv run --extra gazette python -m hanparse_vl.gazette crawl --dates sample --out data/raw_gz
uv run --extra gazette python -m hanparse_vl.gazette build --raw data/raw_gz --out data/gz --train 1200 --val 60
uv run python -m hanparse_vl.examsynth --out data/exam2 --train 800 --val 40
uv run python -m hanparse_vl.sft --ds data/ds_fx --extra data/ds_asm data/charts data/hw2 data/tsyn data/charts_pie \
  data/tlong:2 data/gz:2 data/exam2:2 data/photo_print:2 --prompt v4 --out data/sft_v8

# 4) 평가 세트 만들기: 평가 분할 전체(이정표용) + 검증 분할의 고정 dev 60쪽(반복 실험용)
uv run python -m hanparse_vl.bench build-gt --split test
uv run python -m hanparse_vl.bench build-gt --split val --dev 60
uv run python -m hanparse_vl.bench build-gt --ds data/ds_asm --split test --name asm --sample 39   # 2단 회의록 39쪽(13문서)
uv run python -m hanparse_vl.bench build-gt --ds data/hw --split val --name hw                    # 손글씨 합성 60쪽

# 5) 원본 모델 기준선(Ollama) → 채점
ollama pull qwen3.5:4b-q8_0
uv run python -m hanparse_vl.bench run --model qwen3.5:4b-q8_0 --set dev
uv run python -m hanparse_vl.bench score --model qwen3.5:4b-q8_0 --set dev

# 6) Apple Silicon 에서 LoRA 학습(MLX) → 실행 → 채점
uv sync --extra mlx
uv run python -m hanparse_vl.sft --prompt v4 --extra data/charts --out data/sft
uv run --extra mlx python -m mlx_vlm.train --model mlx-community/Qwen3.5-4B-4bit --data data/sft \
  --train-type lora --lora-rank 8 --lora-alpha 16 --learning-rate 1e-4 --batch-size 1 --iters 30 \
  --grad-checkpoint --max-seq-length 6144 --train-on-completions --output-path runs/lora
uv run --extra mlx python -m hanparse_vl.mlx_run --model mlx-community/Qwen3.5-4B-4bit --adapter runs/lora --tag lora --prompt v4 --set dev
uv run python -m hanparse_vl.bench score --model mlx --tag lora --set dev

# 7) NVIDIA GPU(8GB, WSL2)에서 4비트 QLoRA 학습(PyTorch) → 어댑터 합치기 → vLLM 실행 → 채점(D-036·D-037)
#    학습 환경: torch(CUDA)·transformers 5·peft·bitsandbytes·liger-kernel·easyocr / 실행 환경: vLLM
uv run python -m hanparse_vl.mois --manifest data/manifest_mois.jsonl --out data/raw_mois   # 행정안전부 보도자료(KoOCR 과 겹치는 3건은 목록에서 뺌)
uv run python -m hanparse_vl.align --raw data/raw_mois && uv run python -m hanparse_vl.dataset --raw data/raw_mois --out data/ds_mois
python -m hanparse_vl.figtext --engine easyocr --ds data/ds_mois --raw data/raw_mois       # 그림 글자(EasyOCR, 같은 거름 규칙)
python -m hanparse_vl.figcheck crops --ds data/ds_mois --raw data/raw_mois
python -m hanparse_vl.figcheck read --ds data/ds_mois --model <Qwen3.5-4B 폴더>             # 같은 그림을 원본 모델로 다시 읽기(vLLM)
python -m hanparse_vl.figcheck apply --ds data/ds_mois                                      # 두 OCR 이 맞는 그림만 글자 정답
uv run python -m hanparse_vl.sft --ds data/ds_mois --extra data/ds_asm data/charts data/hw2 data/tsyn data/charts_pie \
  data/tlong:2 data/exam2:2 data/photo_print:2 data/charts3 --prompt v4 --out data/sft_v10
python -m hanparse_vl.torch_train --model <Qwen3.5-4B 폴더> --data data/sft_v10 --output-path runs/e020 \
  --iters 3000 --learning-rate 1e-4 --warmup 50 --min-lr 1e-5 --lora-rank 16 --lora-alpha 32 --seed 20
python -m hanparse_vl.merge_lora --model <Qwen3.5-4B 폴더> --adapter runs/e020/step_0003000 --out <합친 모델 폴더>
python -m hanparse_vl.vllm_run --model <합친 모델 폴더> --tag e020 --set dev_mois asm hw2 chart2 koocr_s5 --prompt v4
uv run python -m hanparse_vl.bench score --model vllm --tag e020 --set dev_mois
uv run python -m hanparse_vl.koocr score --model vllm --tag e020 --set koocr_s5
```

KoOCR-Bench v2 는 [schift-io/koocr-bench-v2](https://huggingface.co/datasets/schift-io/koocr-bench-v2) 를 `data/koocr` 에 받고 `python -m hanparse_vl.koocr setup` 으로 채점기 환경을 만든 뒤 `python -m hanparse_vl.koocr gt` → `mlx_run --set koocr` → `koocr score` 순서로 잽니다(평가 전용, 학습에 쓰지 않음). 이 프로젝트는 AI Hub 자료를 쓰지 않으므로, 채점은 공식 전체 점수와 함께 벤치마크 안의 AI Hub 출처 쪽을 뺀 점수(`_noaihub`)도 냅니다(D-025).

KDoc-OCRBench-V2(공공 PDF 849쪽, olmOCR-Bench 형식 단위 시험 56,197개, D-049)는 [ONTHEIT/KDoc-OCRBench-V2](https://huggingface.co/datasets/ONTHEIT/KDoc-OCRBench-V2) 를 `data/kdoc` 에 받고 다음 순서로 잽니다(평가 전용, 학습에 쓰지 않음). 채점은 고정한 olmocr 판의 공식 채점기이고, 결과는 시험 파일별 통과율(Baseline·Header/Footer·Long Text·Table)과 그 평균(Overall)입니다. 지어낸 설명 `<desc>` 는 제출 글에서 빼고, 머리글·바닥글은 모델 출력 그대로 둡니다.

```bash
python -m hanparse_vl.kdoc setup                                   # 채점기 환경 data/kdoc/.venv (olmocr[bench] 고정 판)
python -m hanparse_vl.kdoc gt --per-cat 15                         # 분류(통계·보고서·매뉴얼·공고)마다 15쪽 표본: --set kdoc_c15 (전체는 --per-cat 없이 --set kdoc)
python -m hanparse_vl.kdoc overlap --raw data/raw_mois data/raw_asm --out data/kdoc_overlap.tsv   # 학습 원천과 겹치는 쪽
python -m hanparse_vl.vllm_run --model <합친 모델 폴더> --tag e027 --set kdoc_c15 --prompt v4 --retry-loops 1.05
python -m hanparse_vl.kdoc score --model vllm --tag e027 --set kdoc_c15 --exclude data/kdoc_overlap.tsv
```

`--viz` 를 주면 `data/raw/<문서>/viz_p1.png` 에 정렬 상자가 그려집니다.

## 구성

| 경로 | 내용 |
|---|---|
| `hanparse_vl/collect.py` | 정책브리핑 보도자료에서 같은 이름의 HWPX+PDF 첨부 쌍 수집(요청 간 1초) |
| `hanparse_vl/align.py` | HWPX 블록(문단·표 칸)을 PDF 글자 좌표에 정렬. 유일 앵커 + 기대 위치 최근접, 정밀도 측정 |
| `hanparse_vl/dataset.py` | 깨끗한 쪽만 골라 쪽 이미지 + 학습 정답(`target_md`) + 채점 정답 생성, 문서 단위 고정 분할 |
| `hanparse_vl/bench.py` | 평가 세트(전체·층화 dev 표본) 생성, Ollama 실행, 채점(글자 1−CER, 표 TEDS, 읽기 순서 Kendall τ, 그림 블록 수) |
| `hanparse_vl/visual_table.py` | 표 정답 구조를 PDF 에 실제로 그려진 테두리에 맞추기: 일부 구간에만 그려진 경계에서 그려지지 않은 구간의 칸 합치기(점선 포함) |
| `hanparse_vl/loop.py` | 같은 줄 묶음이 되풀이되는 출력 감지(실행 중 멈춤)와 정리 |
| `hanparse_vl/figtext.py` | 그림 영역을 원본 해상도로 다시 그려 macOS 내장 OCR 로 읽고, 글자 위주 그림만 그림 블록 안 가짜 정답으로 넣기. 여러 단 그림은 XY-cut 으로 단마다 읽고, 쪽 이미지에서 12px 미만 글씨는 빼며 그 때문에 30% 넘게 줄면 빈 그림으로 |
| `hanparse_vl/charts.py` | 데이터 표(공공 통계)로 한국어 차트(막대·꺾은선·원 등)를 무작위 양식으로 그려 '차트 → 표' 학습·평가 데이터 만들기 |
| `hanparse_vl/tablesynth.py` | 여러 줄 열 머리·대분류 rowspan·넓은 통계표 모양의 표를 무작위 구조로 그린 합성 쪽(병합 칸 경계는 항상 선으로 보이게) |
| `hanparse_vl/describe.py` | 숫자 데이터 표·차트 뒤 `<desc>` 설명 정답(수치로만 생성)과 설명 사실 정확도 채점 |
| `hanparse_vl/koocr.py` | KoOCR-Bench v2(평가 전용) 하네스: 평가 세트·제출 파일 변환·공식 채점, 벤치마크 원문서를 수집에서 빼는 목록 |
| `hanparse_vl/kdoc.py` | KDoc-OCRBench-V2(평가 전용) 하네스: 쪽 그림·표본 세트, olmOCR-Bench 채점 폴더·공식 채점, 학습 원천과 겹치는 쪽 찾기 |
| `hanparse_vl/assembly.py` | 국회 회의록(제17~21대, 2단, 공공누리 제1유형) HWP+PDF 수집. 정렬·데이터셋은 `--span-check` 로 쪽마다 PDF 글자층과 대조 |
| `hanparse_vl/handwriting.py` | OFL 한국어 손글씨체로 손편지 모양 합성 데이터(편지지·줄·글자 흔들기·잉크·잡음) |
| `hanparse_vl/sft.py` | 데이터셋을 학습용 대화 형식(지시문 + 정답, 쪽 이미지)으로 내보내기 |
| `hanparse_vl/mlx_run.py` | MLX 로 모델(+LoRA 어댑터)을 평가 쪽마다 실행해 채점용 예측 파일 생성 |
| `hanparse_vl/mois.py` | 행정안전부 보도자료에서 같은 이름의 HWPX+PDF 첨부 짝 수집(공공누리 0·1유형, 요청 간 1초), 목록 그대로 다시 받기 |
| `hanparse_vl/torch_train.py` | NVIDIA GPU 8GB 에서 4비트 NF4 QLoRA 학습: 답에만 손실, 융합 손실·체크포인팅, 이어하기, 종료 신호를 받으면 저장 |
| `hanparse_vl/merge_lora.py` | LoRA 어댑터를 bf16 원본에 합쳐 한 폴더로(평가·공개용) |
| `hanparse_vl/vllm_run.py` | vLLM(실행 때 FP8)으로 평가 쪽마다 실행해 채점용 예측 파일 생성. 되풀이 멈춤은 mlx_run 과 같은 규칙 |
| `hanparse_vl/figcheck.py` | EasyOCR 그림 글자를 원본 모델로 한 번 더 읽어, 두 OCR 의 글자 구성이 맞는 그림만 글자 정답으로 |
| `hanparse_vl/notesynth.py` | 줄마다 가로줄을 친 2단 정리 노트 모양 합성 쪽(번호 제목·글머리표·형광 강조) |
| `hanparse_vl/average_models.py` | 같은 원본에서 갈라진 합친 모델들의 가중치를 텐서마다 평균(모델 수프) |
| `hanparse_vl/release.py` | 공개용 어댑터 묶음 만들기: 가중치·설정(바탕 모델 이름)·모델 카드·지시문·sha256 |
| `docs/model-card.md` | 공개 모델 카드(쓰는 법·평가·한계·학습·라이선스와 출처) |
| `research/plot_goal.py` | README 목표 그림(목표 지표 9개를 실행마다 점으로, 지표마다 목표선) |
| `data/manifest.jsonl` | 연구에 쓴 문서 목록(주소·라이선스 표기, 공공누리 0·1유형만). 원본 파일은 포함하지 않음 |
| `data/manifest_mois.jsonl`, `data/manifest_asm.jsonl` | E-020 부터 쓴 행정안전부 보도자료 1,295건·국회 회의록 205회의 목록 |
| `research/` | 연구 일지·실험 기록·관련 연구 정리 |

## 데이터와 라이선스

- **코드**: Apache-2.0.
- **원본 문서**: [대한민국 정책브리핑](https://www.korea.kr) 보도자료 첨부입니다.
  - 보도자료마다 공공누리 유형이 다릅니다. "텍스트에 한하여" 제0유형 또는 제1유형(출처표시)이 표시된 문서만 씁니다. 2~4유형과 미부착 문서는 받지 않습니다.
  - **사진·이미지 등은 별도 저작권**입니다. 그래서 이 레포는 원본 파일·쪽 이미지·정답 텍스트를 올리지 않습니다. 목록과 재현 스크립트만 둡니다.
- **E-020 부터의 원본 문서**: [행정안전부](https://www.mois.go.kr) 보도자료 첨부(본문에 공공누리 제0·1유형이 표시된 글만)와 국회 회의록(공공누리 제1유형)입니다. 같은 이유로 목록만 둡니다.
- 학습한 모델과 데이터셋을 공개할 때의 범위는 연구 일지에 결정과 함께 기록합니다.

## 출처 표시

본 연구는 대한민국 정책브리핑(www.korea.kr)의 공공누리 제0·1유형 자료와 국회 회의록(record.assembly.go.kr, 공공누리 제1유형)을 이용합니다. 손글씨 합성에는 SIL Open Font License 글꼴(나눔손글씨 등, google/fonts)을 씁니다. HWP/HWPX 해석에는 [hwpdown](https://github.com/LeeGyeongPil/hwpdown)을 씁니다.
