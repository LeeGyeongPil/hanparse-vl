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

![Base Qwen3.5-4B baseline: text 0.878, table TEDS 0.162 overall, 0.502 on real data tables](docs/images/baseline.en.png)

*Figure 1. Scores of the base model before training. The dashed line is the 0.95 target.*

| Step | What | Result |
|---|---|---|
| Data pilot | Aligned 49 HWPX+PDF pairs of government press releases | 99.5% of blocks placed; precision (text inside the box matches): paragraphs 95.8%, tables 90.3% |
| Baseline | Qwen3.5-4B (Q8, before any training) on 50 clean pages | text 1−CER **0.878**; table TEDS **0.162** (**0.502** on real data tables only); 42 s/page on an M3 with 16 GB |

What the baseline shows:
- The base model often writes tables as Markdown despite the instruction, which loses merged cells.
- Some pages fall into repetition loops.
- It misreads some personal names.
- 82% of the "tables" in the labels are layout boxes drawn with the HWP table tool. The next step separates these layout boxes from real tables.

Details: [research/experiments.md](research/experiments.md).

## Reproduce

```bash
git clone https://github.com/LeeGyeongPil/hanparse-vl && cd hanparse-vl
uv sync
uv run python -m hanparse_vl.collect --manifest data/manifest.jsonl   # download the same documents (not stored in this repo)
uv run python -m hanparse_vl.align --viz 3                            # align HWPX blocks to PDF positions and measure precision
uv run python -m hanparse_vl.dataset                                   # page dataset, fixed document-level split 8:1:1
uv run python -m hanparse_vl.bench build-gt --split test               # full test split (milestones)
uv run python -m hanparse_vl.bench build-gt --split val --dev 60       # fixed 60-page dev sample from val (iterations)
ollama pull qwen3.5:4b-q8_0
uv run python -m hanparse_vl.bench run --model qwen3.5:4b-q8_0 --set dev
uv run python -m hanparse_vl.bench score --model qwen3.5:4b-q8_0 --set dev
# LoRA on Apple Silicon (MLX)
uv sync --extra mlx
uv run python -m hanparse_vl.sft --out data/sft
uv run --extra mlx python -m mlx_vlm.train --model mlx-community/Qwen3.5-4B-4bit --data data/sft \
  --train-type lora --lora-rank 8 --lora-alpha 16 --learning-rate 1e-4 --batch-size 1 --iters 30 \
  --grad-checkpoint --max-seq-length 6144 --train-on-completions --output-path runs/lora
uv run --extra mlx python -m hanparse_vl.mlx_run --model mlx-community/Qwen3.5-4B-4bit --adapter runs/lora --tag lora --set dev
uv run python -m hanparse_vl.bench score --model mlx --tag lora --set dev
```

## Data and licence

- **Code:** Apache-2.0.
- **Source documents:** attachments of press releases on [korea.kr](https://www.korea.kr). The KOGL type differs per release; only releases whose **text** is under KOGL Type 0 or Type 1 (attribution) are used. Types 2–4 and unlicensed releases are skipped. Photos and images have separate copyright holders.
- For that reason this repository does not include source files, page images or label text. It includes only the document list and the scripts to reproduce them.

## Attribution

This research uses KOGL Type 0 and Type 1 material from the Korea Policy Briefing (www.korea.kr).
