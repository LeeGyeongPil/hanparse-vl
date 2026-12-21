---
license: apache-2.0
base_model: Qwen/Qwen3.5-4B
library_name: peft
pipeline_tag: image-text-to-text
language:
- ko
tags:
- document-ai
- ocr
- table-recognition
- korean
- hwp
- lora
---

# hanparse-vl 4B (LoRA, E-027)

[![GitHub: hanparse-vl](https://img.shields.io/badge/GitHub-hanparse--vl-181717?logo=github&logoColor=fff)](https://github.com/LeeGyeongPil/hanparse-vl)

한국어 문서 쪽 이미지를 넣으면 구조화 텍스트(Markdown + HTML 표)를 내는 [Qwen/Qwen3.5-4B](https://huggingface.co/Qwen/Qwen3.5-4B)의 LoRA 어댑터입니다. 연구 과정·실패·판정 규칙은 [GitHub 레포](https://github.com/LeeGyeongPil/hanparse-vl)의 `research/` 에 모두 있습니다. English summary below.

- 병합 칸을 `rowspan`/`colspan` 으로 살린 HTML 표
- 2·3단 문서의 읽기 순서(왼쪽 단을 끝까지 읽은 뒤 오른쪽 단)
- 차트는 `<figure>` 안에 제목과 수치 표로
- 숫자 표·차트 바로 뒤 `<desc>` 에 한두 문장 설명(보이는 수치만)
- 사진·그림 영역은 `<figure>` 블록(속 글자는 아직 대부분 비워 둠)

## 쓰는 법

학습과 같은 지시문(v4)·같은 프롬프트 모양으로 불러야 합니다: 사용자 차례에 **[쪽 이미지, 지시문]** 순서, 생각 끔(`enable_thinking=False`), 탐욕 생성.

```python
from huggingface_hub import hf_hub_download
from PIL import Image
from peft import PeftModel
from transformers import AutoModelForImageTextToText, AutoProcessor

REPO = "LeeGyeongPil/hanparse-vl-4b-lora"
PROMPT = open(hf_hub_download(REPO, "prompt_v4.txt"), encoding="utf-8").read()   # 이 저장소에 함께 있는 지시문
base = AutoModelForImageTextToText.from_pretrained("Qwen/Qwen3.5-4B", dtype="bfloat16", device_map="auto")
model = PeftModel.from_pretrained(base, REPO)
proc = AutoProcessor.from_pretrained("Qwen/Qwen3.5-4B")

msgs = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": PROMPT}]}]
text = proc.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False, enable_thinking=False)
image = Image.open("page.png").convert("RGB")
inputs = proc(text=[text], images=[image], return_tensors="pt", max_pixels=4_000_000).to(model.device)
out = model.generate(**inputs, max_new_tokens=8192, do_sample=False)
print(proc.batch_decode(out[:, inputs["input_ids"].shape[1]:], skip_special_tokens=True)[0])
```

평가는 어댑터를 bf16 원본에 합친 뒤(`python -m hanparse_vl.merge_lora`) vLLM 으로 했습니다: 실행 때 FP8, 화소 상한 4,000,000(A4 200dpi 쪽이 거의 줄지 않는 크기), 답 길이 상한 8,192, 탐욕. 같은 말을 되풀이하다 멈춘 쪽은 `repetition_penalty 1.05` 로 한 번 더 생성했습니다(`python -m hanparse_vl.vllm_run --retry-loops 1.05`). 8GB GPU 한 장에서 돕니다.

## 평가

점수는 모두 같은 실행 설정(위)으로 잰 값입니다. 자체 평가 세트는 학습에 쓰지 않은 문서(검증·평가 분할)입니다.

| 세트 | 지표 | 원본 Qwen3.5-4B | **이 어댑터(E-027)** | 목표 |
|---|---|---|---|---|
| 행정안전부 보도자료 평가 분할 272쪽 | 글자 1−CER / 표 TEDS(127개) / 읽기 순서 | - | **0.989** / 0.9496 / **1.000** | 0.95 |
| 같은 원천 dev 60쪽 | 글자 / 표 TEDS | 0.706 / 0.424 | **0.992** / 0.949 | 0.95 |
| 2단 국회 회의록 39쪽 | 글자 / 읽기 순서 | 0.596 / 0.817 | **0.989 / 0.995** | 0.95 |
| 합성 손글씨 60쪽 | 글자 | 0.828 | **0.992** | 0.95 |
| 차트 116장 | 수치 / 설명 사실 | 0.563 / 0.985 | **0.966 / 0.970** | 0.95 |
| [KoOCR-Bench v2.0c](https://huggingface.co/datasets/schift-io/koocr-bench-v2) 공개 877쪽 | 공식 종합 | - | **0.862** | |
| | 종합(AI Hub 출처 쪽 제외) | - | **0.868** | 0.90 |
| | 표 / 글자 / 손글씨 / 순서 | - | 0.869 / 0.856 / 0.794 / 0.979 | |

- 표 TEDS 는 목표선(0.95) 바로 아래입니다. 평가 분할 272쪽 중 1쪽은 학습 쪽과 글이 겹치며, 그 쪽을 빼도 글자는 0.988 로 같습니다.
- 원본 열은 이전 실행 설정(화소 상한 2,097,152, 다시 생성 없음)의 값입니다.
- 차트 설명 사실: 값 표시가 없는 차트에서 값 자체를 말한 숫자는 수치 채점과 같은 5%, 계산값(차이·증감률)은 0.5% 로 셉니다(연구 일지 D-044). 모든 숫자를 0.5% 로 세면 0.928 입니다.
- KoOCR-Bench 공개 순위표는 공개 877쪽에 비공개 193쪽을 더한 1,070쪽이 기준이라 같은 숫자가 아닙니다. 참고로 그 표에서 공식 종합 0.86 안팎은 PaddleOCR-VL-1.8(0.864) · chandra-ocr-2(0.860) 근처이고, 같은 원본을 미세조정한 OCRia-1 은 0.841 입니다.

![목표 지표 9개: 원본·E-024·E-027 점수와 목표선. E-027 은 dev 글자 0.992·읽기 순서 1.000·회의록 0.989/0.995·손글씨 0.992·차트 수치 0.966·차트 설명 사실 0.970 이 목표를 넘고, dev 표 TEDS 0.949·공개 벤치마크 0.890 이 목표선 바로 아래](images/goal.ko.png)

*그림. 목표 지표(작은 세트 335쪽: dev 60쪽·회의록 39쪽·손글씨 60쪽·차트 116장·KoOCR-Bench 표본 60쪽). 세로 막대가 목표(KoOCR-Bench 0.90, 나머지 0.95)이고 오른쪽 열이 E-027 값입니다(굵은 글씨는 목표를 넘음). E-024 는 바로 앞 기준 실행입니다. 맨 아래 KoOCR-Bench 0.890 은 60쪽 표본 값이라, 위 표의 공개 877쪽 값(0.868)과 다릅니다. GitHub 레포의 `research/plot_goal.py` 로 그렸습니다.*

## 한계

- **손글씨**: 실제 손글씨 사진은 약합니다(KoOCR-Bench 손글씨 글자 오류 0.15~0.21). 학습한 손글씨는 OFL 손글씨체로 그린 합성뿐입니다.
- **빽빽한 통계표**: 통계 보고서의 넓은 표(KoOCR-Bench 0.825)와 일반 표(0.795)에서 여러 단 머리의 병합 범위를 자주 틀립니다.
- **그림 속 글자**: 사진·그림 블록 안의 글자는 대부분 비워 둡니다.
- **설명**: `<desc>` 는 정해진 틀(가장 큰·작은 값, 처음과 끝의 증감)을 따른 짧은 문장이고, 값 표시가 없는 차트의 숫자는 눈금으로 어림한 값입니다.
- 학습 문서는 한국 공공기관 보도자료·국회 회의록과 합성 쪽입니다. 다른 분야(의료·법률 서식, 영수증, 화면 캡처 등)에서는 확인하지 않았습니다.
- 생성 모델이라 없는 글자를 지어낼 수 있습니다. 중요한 문서는 원문과 대조해 쓰세요.

## 학습

- 방법: 원본을 4비트 NF4 로 올린 QLoRA, rank 16 / alpha 32, 언어 모델의 선형 층 전부(주의 q/k/v/o, 선형 주의 in_proj_qkv/in_proj_z/out_proj, MLP). 그림 인코더는 그대로입니다. 손실은 답에만 둡니다. 배치 1, NVIDIA RTX 5060 8GB 한 장.
- 이어진 실행: E-020(원본에서 3,000스텝, 최고 학습률 1e-4) → E-021(아직 안 본 쪽 6,000스텝) → E-023(남은 쪽 + 줄 친 노트 5,101스텝) → E-024(표가 있는 쪽·차트 중심 5,027스텝, 3e-5) → **E-027**(같은 구성 5,027스텝, 2e-5). 모두 합쳐 약 24,000스텝, 약 27시간입니다. 실행마다 유지·폐기 기준을 학습 전에 적고 판정했습니다.
- 데이터(약 13,500쪽 + 보강): 행정안전부 보도자료 HWPX+PDF 1,295건(HWPX 구조를 PDF 쪽에 정렬한 정답), 국회 회의록 205회의(2단), 실제 표·합성 표로 그린 차트, 여러 단 머리 합성 표·긴 표, 2단 문제지 모양, 인쇄 문서 사진, 손글씨체 합성, 줄 친 노트 합성. AI Hub 자료는 쓰지 않았습니다. KoOCR-Bench 표 쪽과 글이 겹치는 행정안전부 문서 3건은 모든 분할에서 뺐습니다.

## 라이선스와 출처

- 어댑터: Apache-2.0. 원본 [Qwen/Qwen3.5-4B](https://huggingface.co/Qwen/Qwen3.5-4B) 도 Apache-2.0 입니다.
- 이 모델은 행정안전부(www.mois.go.kr) 보도자료 중 공공누리 제0·1유형이 표시된 자료와 국회 회의록(record.assembly.go.kr, 공공누리 제1유형)을 이용해 학습했습니다. 손글씨 합성에는 SIL Open Font License 글꼴(나눔손글씨 등)을, HWP/HWPX 해석에는 [hwpdown](https://github.com/LeeGyeongPil/hwpdown)을 썼습니다.
- 학습 문서·쪽 이미지·정답은 함께 공개하지 않습니다(사진 등은 별도 저작권). 쓴 문서 목록과 재현 스크립트는 GitHub 레포에 있습니다.

---

## English summary

A LoRA adapter for Qwen/Qwen3.5-4B that reads a Korean document page image and writes Markdown with HTML tables (merged cells as rowspan/colspan), reading order for multi-column pages, charts as a title plus a value table inside `<figure>`, and a one- or two-sentence `<desc>` after numeric tables and charts. Call it with the training prompt (`prompt_v4.txt`), image first, thinking disabled, greedy decoding; evaluation used a 4,000,000-pixel image cap and an 8,192-token answer limit.

On held-out pages of its own sources it reaches text 1−CER 0.989 and table TEDS 0.9496 (272 pages, 127 tables, just under the 0.95 target), 0.989/0.995 on two-column minutes and 0.966/0.970 on chart values/description facts. On the 877 public KoOCR-Bench v2.0c pages it scores 0.862 official and 0.868 without AI Hub-sourced pages (the public leaderboard uses 1,070 pages including a holdout, so the numbers are not the same). Weak spots: real handwriting, dense statistics tables, text inside figures. Trained with 4-bit QLoRA (rank 16) on one 8 GB GPU in about 27 hours, from KOGL Type 0/1 press releases of the Ministry of the Interior and Safety, National Assembly minutes (KOGL Type 1) and synthetic pages; no AI Hub data. Adapter license: Apache-2.0. The full research log is in the GitHub repository.

![Nine target metrics: base, E-024 and E-027 against their targets. E-027 passes dev text 0.992, reading order 1.000, minutes 0.989/0.995, handwriting 0.992, chart values 0.966 and chart description facts 0.970; dev table TEDS 0.949 and KoOCR-Bench 0.890 sit just under their lines](images/goal.en.png)

*Figure. Target metrics on the small evaluation sets (335 pages: dev 60, minutes 39, handwriting 60, charts 116, KoOCR-Bench sample 60). The vertical tick is the target (0.90 for KoOCR-Bench, 0.95 otherwise); the right column is E-027 (bold = passes); E-024 is the previous reference run. The KoOCR-Bench 0.890 is the 60-page sample, not the 877-page figure above (0.868). Drawn by `research/plot_goal.py` in the GitHub repository.*
