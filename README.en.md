# hanparse-vl: Korean document understanding model (research)

[한국어](README.md)

hanparse-vl is an open research project. The goal is to fine-tune **one small vision-language model** that reads a Korean document page image and writes structured text:
- tables as HTML, with merged cells kept
- the correct reading order on 2- and 3-column pages
- chart data as tables
- Korean descriptions of figures and tables, kept separable from the transcription

The base model is Qwen3.5-4B (Apache-2.0). The whole process, failures included, is logged in this repository.

> **Status:** research in progress. No model has been released yet. Progress log: [research/LOG.md](research/LOG.md) (Korean).

## Why

- Most small models that read Korean documents well come with usage restrictions (non-commercial, AGPL or custom licences). The permissively licensed ones were trained on little data.
- The weakest spot on Korean documents is **tables with merged cells**. On a public Korean benchmark, the best table pass rate is around 58%.
- Korean public agencies often publish the same document as **both HWPX and PDF**.
  - The HWPX gives the exact table structure (rowspan/colspan), parsed with [hwpdown](https://github.com/LeeGyeongPil/hwpdown).
  - The PDF gives the page as people see it.
  - Pairing the two produces training data with **exact labels and no manual annotation**.

## Targets

| Metric | Measured on | Target |
|---|---|---|
| Text accuracy (1−CER) | own eval set (printed and scanned public documents) | ≥ 0.95 |
| Table structure + content (TEDS) | same set | ≥ 0.95 |
| Reading order (incl. 2–3 columns) | same set | ≥ 0.95 |
| Chart → table value match | charts rendered from public statistics | ≥ 0.95 |
| Factual accuracy of figure/table descriptions | 200 descriptions | ≥ 0.95 |
| KoOCR-Bench v2 total | public comparison | ≥ 0.90 |

## Results so far

![60-page dev set: base text 0.70, tables 0.47; LoRA 30 steps 0.81, 0.53; LoRA 300 steps 0.91, 0.79](docs/images/results.en.png)

*Figure 1. Scores on the fixed 60-page dev set (20 table, 20 figure and 20 text pages). The dashed line is the 0.95 target.*

| Step | What | Result |
|---|---|---|
| Data | Aligned 1,300 KOGL Type 0/1 press releases (HWPX+PDF) | 99.7% of blocks placed; precision: paragraphs 97.9%, tables 91.7% → 2,415 train / 329 val / 309 test pages |
| Baseline | Qwen3.5-4B 4-bit (MLX), dev 60 pages | text 0.697, table TEDS 0.472, 44 s/page |
| LoRA, 30 steps | rank 8 on a laptop (M3, 16 GB), 29 min | text 0.807, text-only pages 0.944, table TEDS 0.532 |
| LoRA, 300 steps | same setup, about 6 hours, figure-text labels included | text **0.912**, text-only pages **0.962**, table TEDS **0.786** (20 of 22 tables written as tables), figure text 0.37 |

Text and tables improved a lot at 300 steps. Still missing:
- Text inside figures (0.37) is the weakest part. Where short lines follow each other the model sometimes repeats a block of lines, so generation now stops when it detects such a loop.
- Contact tables are labeled with two different structures that look the same on the page, because the source HWP files use invisible borders.
- The 100- and 200-step checkpoints scored lower than 300 steps (unstable midway).

Now training 600 more steps from the 300-step adapter on 6,086 mixed pages: press releases, charts, synthetic handwriting and two-column assembly minutes (D-017). Details: [research/experiments.md](research/experiments.md) (Korean).

## Reproduce

```bash
git clone https://github.com/LeeGyeongPil/hanparse-vl && cd hanparse-vl
uv sync
uv run python -m hanparse_vl.collect --manifest data/manifest.jsonl   # download the same documents (not stored in this repo)
uv run python -m hanparse_vl.align --viz 3                            # align HWPX blocks to PDF positions and measure precision
uv run python -m hanparse_vl.dataset                                   # page dataset, fixed document-level split 8:1:1
uv run --extra ocr python -m hanparse_vl.figtext                       # macOS: OCR text inside figures as pseudo-labels (uv sync --extra ocr)
uv run --with matplotlib python -m hanparse_vl.charts                  # chart -> table data from statistics tables (+ data/bench/gt_chart.json)
uv run python -m hanparse_vl.assembly --per-term 24                    # two-column assembly minutes (HWP+PDF, KOGL Type 1)
uv run python -m hanparse_vl.align --raw data/raw_asm && uv run python -m hanparse_vl.dataset --raw data/raw_asm --out data/ds_asm --span-check   # paragraphs crossing a page break keep only the visible part
uv run --with fonttools python -m hanparse_vl.handwriting --fonts data/fonts   # synthetic handwritten letters from OFL fonts (half styled as phone photos; --out data/hw2)
uv run python -m hanparse_vl.bench build-gt --split test               # full test split (milestones)
uv run python -m hanparse_vl.bench build-gt --split val --dev 60       # fixed 60-page dev sample from val (iterations)
uv run python -m hanparse_vl.bench build-gt --ds data/ds_asm --split test --name asm --sample 39   # 39 two-column minutes pages
uv run python -m hanparse_vl.bench build-gt --ds data/hw --split val --name hw                    # 60 synthetic handwriting pages
ollama pull qwen3.5:4b-q8_0
uv run python -m hanparse_vl.bench run --model qwen3.5:4b-q8_0 --set dev
uv run python -m hanparse_vl.bench score --model qwen3.5:4b-q8_0 --set dev
# LoRA on Apple Silicon (MLX)
uv sync --extra mlx
uv run python -m hanparse_vl.sft --prompt v4 --extra data/charts --out data/sft
uv run --extra mlx python -m mlx_vlm.train --model mlx-community/Qwen3.5-4B-4bit --data data/sft \
  --train-type lora --lora-rank 8 --lora-alpha 16 --learning-rate 1e-4 --batch-size 1 --iters 30 \
  --grad-checkpoint --max-seq-length 6144 --train-on-completions --output-path runs/lora
uv run --extra mlx python -m hanparse_vl.mlx_run --model mlx-community/Qwen3.5-4B-4bit --adapter runs/lora --tag lora --prompt v4 --set dev
uv run python -m hanparse_vl.bench score --model mlx --tag lora --set dev
```

KoOCR-Bench v2: download [schift-io/koocr-bench-v2](https://huggingface.co/datasets/schift-io/koocr-bench-v2) into `data/koocr`, then run `python -m hanparse_vl.koocr gt`, `mlx_run --set koocr` and `python -m hanparse_vl.koocr score` (evaluation only; never used for training).

Table labels follow the borders actually drawn in the PDF (`visual_table.py`): where a row or column boundary is drawn only in part of a table, cells across the undrawn part are merged (HWP files often split one visible cell with invisible borders). Generation stops when the same block of lines starts repeating (`loop.py`).

## Data and licence

- **Code:** Apache-2.0.
- **Source documents:** attachments of press releases on [korea.kr](https://www.korea.kr). The KOGL type differs per release; only releases whose **text** is under KOGL Type 0 or Type 1 (attribution) are used. Types 2–4 and unlicensed releases are skipped. Photos and images have separate copyright holders.
- For that reason this repository does not include source files, page images or label text. It includes only the document list and the scripts to reproduce them.

## Attribution

This research uses KOGL Type 0 and Type 1 material from the Korea Policy Briefing (www.korea.kr) and National Assembly minutes (record.assembly.go.kr, KOGL Type 1). Synthetic handwriting uses fonts under the SIL Open Font License (Nanum Pen Script and others from google/fonts).
