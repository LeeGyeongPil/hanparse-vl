# hanparse-vl: Korean document understanding model (research)

[![Hugging Face: hanparse-vl-4b-lora](https://img.shields.io/badge/Hugging%20Face-hanparse--vl--4b--lora-FFD21E?logo=huggingface&logoColor=000)](https://huggingface.co/LeeGyeongPil/hanparse-vl-4b-lora)

[한국어](README.md)

hanparse-vl is an open research project. The goal is to fine-tune **one small vision-language model** that reads a Korean document page image and writes structured text:
- tables as HTML, with merged cells kept
- the correct reading order on 2- and 3-column pages
- chart data as tables
- Korean descriptions of figures and tables, kept separable from the transcription

The base model is Qwen3.5-4B (Apache-2.0). The whole process, failures included, is logged in this repository.

> **Status:** training paused at E-027 (D-048). The adapter is public on Hugging Face: **[LeeGyeongPil/hanparse-vl-4b-lora](https://huggingface.co/LeeGyeongPil/hanparse-vl-4b-lora)** (Apache-2.0; model card source: [docs/model-card.md](docs/model-card.md)). Progress log: [research/LOG.md](research/LOG.md) (Korean). New to fine-tuning? [docs/fine-tuning-guide.md](docs/fine-tuning-guide.md) (Korean) walks through the whole process and the reasons.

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
| KoOCR-Bench v2 total without AI Hub-sourced pages | public comparison (the official total is reported too) | ≥ 0.90 |

The AI Hub-sourced pages in KoOCR-Bench (part of the handwriting slices) are left out of the target: this project does not use AI Hub data, so training cannot improve them (D-034).

## Results so far

![Nine target metrics on the new setup: base, E-024 and E-027 against their targets. E-027 passes dev text 0.992, reading order 1.000, minutes 0.989/0.995, handwriting 0.992, chart values 0.966 and chart description facts 0.970; dev table TEDS 0.949 and KoOCR-Bench 0.890 sit just under their lines](docs/images/goal.en.png)

*Figure 1. Target metrics on the new setup (small sets, 335 pages). The vertical tick is the target (0.90 for KoOCR-Bench, 0.95 otherwise); the right column is E-027 (bold = passes); E-024 and E-027 use the D-039 and D-041 run setting. Large-set values (272-page test split, 238-page KoOCR-Bench sample) are in the new-setup table below. Drawn by `research/plot_goal.py`.*

![60-page dev set with table labels from drawn borders: base text 0.70, tables 0.45; LoRA 300 steps 0.90, 0.71; mixed 600 steps 0.88, 0.85; table synthesis (E-014) 0.93, 0.91](docs/images/results.en.png)

*Figure 2. Earlier setup (MLX): scores on the fixed 60-page dev set (20 table, 20 figure and 20 text pages). Table labels follow the borders drawn in the PDF (D-018). The dashed line is the 0.95 target.*

| Step | What | Result |
|---|---|---|
| Data | Aligned 1,300 KOGL Type 0/1 press releases (HWPX+PDF) | 99.7% of blocks placed; precision: paragraphs 97.9%, tables 91.7% → 2,415 train / 329 val / 309 test pages |
| Baseline | Qwen3.5-4B 4-bit (MLX), dev 60 pages | text 0.697, table TEDS 0.454, 44 s/page |
| + complex table synthesis (E-014) | back to full HTML tables, plus 1,000 synthetic pages with multi-row headers, merged cells and wide statistics tables and 200 pie charts (7,286 pages), 600 steps | text **0.932**, text-only pages **0.982**, table TEDS **0.905** (21 of 22 tables), chart values 0.890 and descriptions 0.881, KoOCR-Bench sample total **0.823** (8,192-token answer cap; 0.873 without AI Hub-sourced pages; general tables 0.608 → 0.872; 0.781 with a 4,096-token cap) |
| + four extra data sets (E-016) | long tables, real Official Gazette table pages, two-column question pages and photos of printed pages, each twice (v8, 12,750 rows), 600 steps from E-014 | KoOCR-Bench sample total **0.827** (0.872 without AI Hub-sourced pages; KOSTAT wide tables 0.664 → 0.749; reading order 0.948 → **0.974**), dev text 0.911 and table TEDS 0.904, chart values 0.867 and descriptions 0.826 (fewer charts seen) |
| + more charts (E-017) | 1,190 new charts of the weaker kinds (half without value labels), 13,940 rows (v9), 600 steps from E-016 | charts without value labels 0.775 → 0.830 and grouped bars 0.839 → 0.907, but chart2 overall (values 0.884, descriptions 0.813) moved within noise. Repetition stops rose to 6 of 343 pages, so dev text fell to 0.869, tables to 0.838 and minutes to 0.948 (the same as E-016 without those pages). KoOCR-Bench 0.818. **Discarded** |
| + lower learning rate (E-019) | continued from E-014 on v9 with the peak learning rate lowered to 2e-5 (cosine down to 5e-6); finishes E-018 from step 300 | chart values 0.896 and descriptions 0.869, KoOCR-Bench reading order 0.977, but 8 of 343 pages got stuck repeating an empty figure block, so dev text fell to 0.883 and tables to 0.861; KoOCR-Bench 0.801 (0.847 without AI Hub-sourced pages). Without those pages dev text is 0.940 (E-014: 0.928). **Discarded** |

Synthetic tables lifted the dev tables and general tables a lot, and the extra data (E-016) lifted wide tables and reading order. KoOCR-Bench is scored with an 8,192-token answer cap, the same condition as the public leaderboard. Still missing:
- The KoOCR-Bench total without AI Hub-sourced pages, which the target uses, is 0.847-0.873 (E-014, E-016, E-017, E-019), still short of 0.90 (D-034). The official total is 0.801-0.827. Most of the gap in the official total is handwriting (0.67-0.70) and tables (0.805-0.865; KOSTAT wide tables 0.66-0.75). Handwriting is about 0.92 without the AI Hub-sourced pages, so the target leaves out the part that only AI Hub data could improve, and this project does not use AI Hub data.
- The 60-page KoOCR-Bench sample has 5 pages per category, so the total has a standard error of about 0.03-0.05. The four runs differ by 0.026 or less, which is within that even when compared page by page.
- E-014 still has the smallest remaining gap to the target (0.219; E-016 0.320, E-017 0.441, E-019 0.344). Three runs continued from E-014 each lost elsewhere about as much as they gained, and even with the lower learning rate (E-019) more pages got stuck repeating an empty figure block (of 343 pages: E-014 2, E-017 6, E-019 8). Continued training from E-014 stops here.
- Charts are furthest from the 0.95 target: values 0.867-0.896, description facts 0.813-0.881. Pie chart values (0.63-0.69) barely move.
- Text inside figures (0.21-0.29) stays low because the model disagrees with the labels about where a figure ends.

**New setup (from E-020).** Training and evaluation moved to an NVIDIA RTX 5060 8GB GPU (WSL2, PyTorch, vLLM) (D-036). With new sources, v10 (13,501 rows, same mix as v9) was rebuilt from 1,295 press releases of the Ministry of the Interior and Safety and 205 National Assembly minutes (D-037). The evaluation sets changed, so these scores are not compared with the table above; the base model (B0) is measured through the same path (vLLM) and compared page by page.

| Metric (new setup) | Base (B0) | E-020 | E-024 | E-027 · [on Hugging Face](https://huggingface.co/LeeGyeongPil/hanparse-vl-4b-lora) | Target |
|---|---|---|---|---|---|
| dev 60 pages: text / table TEDS / reading order | 0.706 / 0.424 / 1.000 | 0.987 / 0.931 / 1.000 | **0.994 / 0.950** / 1.000 | 0.992 / 0.949 / 1.000 | 0.95 |
| test split 272 pages: text / table TEDS (127 tables) | - | 0.972 / 0.930 | 0.983 / **0.9517** | **0.989** / 0.9496 | 0.95 |
| minutes 39 pages: text / reading order | 0.596 / 0.817 | **0.989 / 0.995** | 0.984 / 0.995 | **0.989 / 0.995** | 0.95 |
| handwriting 60 pages: text | 0.828 | 0.987 | **0.994** | 0.992 | 0.95 |
| chart2 116 images: values / description facts | 0.563 / **0.985** | 0.956 / 0.951 | 0.965 / 0.960 | **0.966** / 0.970 | 0.95 |
| KoOCR-Bench 60-page sample total (without AI Hub-sourced pages) | 0.621 | 0.878 | 0.867 | **0.890** | 0.90 |
| KoOCR-Bench 238-page sample total (without AI Hub-sourced pages) | - | 0.846 | 0.871 | **0.879** | 0.90 |
| pages stopped for repetition (small sets 335 / large sets 510) | 24 / - | 3 / 7 | 1 / 1 | **0 / 0** | |
| remaining gap to the target (small sets / large sets) | 2.045 / - | 0.040 / 0.074 | 0.033 / 0.029 | **0.011 / 0.021** | 0 |

Chart description facts use the D-044 scoring rule (on charts without value labels, a number that states a chart value is checked at the same 5% as the value score; derived numbers stay at 0.5%); under the earlier rule they were base 0.964, E-020 0.907, E-024 0.923 and E-027 0.928. E-024 and E-027 are measured with the D-039 and D-041 run setting (image pixel cap 4,000,000; pages stopped for repetition, including repetition inside one line, are generated once more). It only affects KoOCR-Bench and handwriting pages above the pixel cap and pages that repeat; the base and E-020 used the earlier setting.

E-020 trained the base Qwen3.5-4B with 4-bit QLoRA rank 16 for 3,000 steps (about 3.6 hours) and became the first reference on the new setup (D-037). Two more runs on unseen pages (E-021, D-038) and on the remaining pages plus ruled note pages (E-023, D-040) completed one pass over v10, and E-024 made a second, lower-learning-rate pass centred on press-release pages with tables and on charts (D-041). E-024 cut the large-set remaining gap from 0.093 to 0.056 (test-split table TEDS 0.952, KoOCR-Bench 0.835 -> 0.871), and E-027, the same composition once more at a lower learning rate, lowered it further (within the standard error, so by the rule) and is the current reference (D-045). Chart description facts pass after the scoring fix (D-044); on the large sets what remains is the KoOCR-Bench total, 0.879 (target 0.90), and test-split table TEDS just under the line at 0.9496. Details: [research/experiments.md](research/experiments.md) (Korean).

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
uv run python -m hanparse_vl.tablesynth --out data/tsyn                # synthetic statistics-table pages (multi-row headers, merged cells, wide tables)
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
# QLoRA on an NVIDIA GPU (8GB, WSL2, PyTorch) -> merge -> vLLM -> score (D-036, D-037)
uv run python -m hanparse_vl.mois --manifest data/manifest_mois.jsonl --out data/raw_mois   # MOIS press releases (3 docs overlapping KoOCR removed from the list)
uv run python -m hanparse_vl.align --raw data/raw_mois && uv run python -m hanparse_vl.dataset --raw data/raw_mois --out data/ds_mois
python -m hanparse_vl.figtext --engine easyocr --ds data/ds_mois --raw data/raw_mois       # figure text with EasyOCR (same filters)
python -m hanparse_vl.figcheck crops --ds data/ds_mois --raw data/raw_mois && python -m hanparse_vl.figcheck read --ds data/ds_mois --model <Qwen3.5-4B>
python -m hanparse_vl.figcheck apply --ds data/ds_mois                                      # keep figure text only where both OCRs agree
python -m hanparse_vl.torch_train --model <Qwen3.5-4B> --data data/sft_v10 --output-path runs/e020 --iters 3000 --lora-rank 16 --lora-alpha 32
python -m hanparse_vl.merge_lora --model <Qwen3.5-4B> --adapter runs/e020/step_0003000 --out <merged>
python -m hanparse_vl.vllm_run --model <merged> --tag e020 --set dev_mois asm hw2 chart2 koocr_s5 --prompt v4
uv run python -m hanparse_vl.bench score --model vllm --tag e020 --set dev_mois
uv run python -m hanparse_vl.koocr score --model vllm --tag e020 --set koocr_s5
```

KoOCR-Bench v2: download [schift-io/koocr-bench-v2](https://huggingface.co/datasets/schift-io/koocr-bench-v2) into `data/koocr`, create the scorer environment with `python -m hanparse_vl.koocr setup`, then run `python -m hanparse_vl.koocr gt`, `mlx_run --set koocr` and `python -m hanparse_vl.koocr score` (evaluation only; never used for training). This project does not use AI Hub data, so scoring reports the official total and also a score without the benchmark's AI Hub-sourced pages (`_noaihub`, D-025).

KDoc-OCRBench-V2 (849 public-sector PDF pages, 56,197 olmOCR-Bench-style unit tests, D-049): download [ONTHEIT/KDoc-OCRBench-V2](https://huggingface.co/datasets/ONTHEIT/KDoc-OCRBench-V2) into `data/kdoc` and run the steps below (evaluation only; never used for training). Scoring uses the official olmocr scorer at a pinned commit and reports the pass rate per test file (Baseline, Header/Footer, Long Text, Table) and their mean (Overall). Generated `<desc>` text is dropped from the submission; headers and footers are left as the model wrote them.

```bash
python -m hanparse_vl.kdoc setup                                   # scorer environment data/kdoc/.venv (pinned olmocr[bench])
python -m hanparse_vl.kdoc gt --per-cat 15                         # 15 pages per category: --set kdoc_c15 (all pages: omit --per-cat, --set kdoc)
python -m hanparse_vl.kdoc overlap --raw data/raw_mois data/raw_asm --out data/kdoc_overlap.tsv   # pages that also appear in training sources
python -m hanparse_vl.vllm_run --model <merged> --tag e027 --set kdoc_c15 --prompt v4 --retry-loops 1.05
python -m hanparse_vl.kdoc score --model vllm --tag e027 --set kdoc_c15 --exclude data/kdoc_overlap.tsv
```

Table labels follow the borders actually drawn in the PDF (`visual_table.py`): where a row or column boundary is drawn only in part of a table, cells across the undrawn part are merged (HWP files often split one visible cell with invisible borders). Generation stops when the same block of lines starts repeating (`loop.py`).

## Data and licence

- **Code:** Apache-2.0.
- **Source documents:** attachments of press releases on [korea.kr](https://www.korea.kr). The KOGL type differs per release; only releases whose **text** is under KOGL Type 0 or Type 1 (attribution) are used. Types 2–4 and unlicensed releases are skipped. Photos and images have separate copyright holders.
- For that reason this repository does not include source files, page images or label text. It includes only the document list and the scripts to reproduce them.
- **From E-020:** press-release attachments from the [Ministry of the Interior and Safety](https://www.mois.go.kr) (only posts marked KOGL Type 0 or 1) and National Assembly minutes (KOGL Type 1). Lists: `data/manifest_mois.jsonl`, `data/manifest_asm.jsonl`.

## Attribution

This research uses KOGL Type 0 and Type 1 material from the Korea Policy Briefing (www.korea.kr) and National Assembly minutes (record.assembly.go.kr, KOGL Type 1). Synthetic handwriting uses fonts under the SIL Open Font License (Nanum Pen Script and others from google/fonts).
