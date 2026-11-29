"""HWPX(hwpdown IR) 블록을 같은 문서 PDF의 쪽·위치 상자에 정렬한다 (D-002 텍스트 앵커 정렬).

사용: uv run python -m hanparse_vl.align [--raw data/raw] [--viz 5]
- 문단·글상자: 공백을 뺀 정규화 텍스트를 PDF 글자 흐름에서 앞으로만 진행하며 찾는다(정확 일치 → 퍼지).
- 표: 칸 텍스트를 표 길이에 비례한 창 안에서 순서 없이 찾고, 맞은 칸 글자 상자의 합을 표 영역으로 삼는다.
- 결과: 문서마다 align.json, 전체 요약 summary.json. --viz N 이면 앞 N개 문서의 쪽 이미지에 상자를 그린다.
"""
from __future__ import annotations

import argparse, json, re, unicodedata
from dataclasses import dataclass, field
from pathlib import Path

import pypdfium2 as pdfium
from rapidfuzz import fuzz

import hwpdown
from hwpdown.ir import Paragraph, Run, Table, TextBox

WS = re.compile(r"\s+")
MIN_CHARS = 2


def norm(s: str) -> str:
    return WS.sub("", unicodedata.normalize("NFC", s))


# ---------- hwpdown 쪽 ----------
def block_text(b) -> str:
    if isinstance(b, Paragraph):
        return "".join(r.text for r in b.runs if isinstance(r, Run))
    if isinstance(b, TextBox):
        return "\n".join(block_text(x) for x in b.blocks)
    if isinstance(b, Table):
        return "\n".join(block_text(x) for c in b.cells for x in c.blocks)
    return ""


def hwp_blocks(path: Path) -> list[dict]:
    doc = hwpdown.read(str(path))
    out = []
    for sec in doc.sections:
        for b in sec.blocks:
            if isinstance(b, Table):
                cells = [{"r": c.row, "c": c.col, "rs": c.row_span, "cs": c.col_span,
                          "text": norm("".join(block_text(x) for x in c.blocks))} for c in b.cells]
                out.append({"type": "table", "rows": b.rows, "cols": b.cols, "cells": cells,
                            "text": "".join(c["text"] for c in cells)})
            else:
                t = norm(block_text(b))
                out.append({"type": "textbox" if isinstance(b, TextBox) else "para", "text": t})
    return out


# ---------- PDF 쪽 ----------
@dataclass
class Stream:
    text: str = ""
    page: list[int] = field(default_factory=list)          # 글자별 쪽 번호
    box: list[tuple[float, float, float, float]] = field(default_factory=list)  # 글자별 상자(PDF 좌표)
    page_sizes: list[tuple[float, float]] = field(default_factory=list)


def pdf_stream(path: Path) -> Stream:
    st = Stream()
    pdf = pdfium.PdfDocument(str(path))
    chars, pages, boxes = [], [], []
    for pi in range(len(pdf)):
        page = pdf[pi]
        st.page_sizes.append(page.get_size())
        tp = page.get_textpage()
        n = tp.count_chars()
        for ci in range(n):
            ch = tp.get_text_range(ci, 1)
            if not ch or ch.isspace():
                continue
            ch = unicodedata.normalize("NFC", ch)
            try:
                bx = tp.get_charbox(ci)
            except Exception:
                bx = (0, 0, 0, 0)
            for c in ch:
                chars.append(c); pages.append(pi); boxes.append(bx)
        tp.close(); page.close()
    pdf.close()
    st.text, st.page, st.box = "".join(chars), pages, boxes
    return st


def union(boxes):
    xs0, ys0, xs1, ys1 = zip(*boxes)
    return [min(xs0), min(ys0), max(xs1), max(ys1)]


def span_info(st: Stream, a: int, b: int) -> dict:
    by_page: dict[int, list] = {}
    for i in range(a, b):
        by_page.setdefault(st.page[i], []).append(st.box[i])
    return {"pages": sorted(by_page), "bbox": {p: union(v) for p, v in by_page.items()}}


def find_fuzzy(hay: str, needle: str) -> tuple[int, int, float] | None:
    al = fuzz.partial_ratio_alignment(needle, hay, score_cutoff=80)
    if al is None:
        return None
    return al.dest_start, al.dest_end, al.score / 100


def text_health(s: str) -> dict:
    n = max(len(s), 1)
    hangul = sum("가" <= c <= "힣" for c in s)
    pua = sum(0xE000 <= ord(c) <= 0xF8FF for c in s)
    return {"chars": len(s), "hangul_ratio": round(hangul / n, 3), "pua_ratio": round(pua / n, 4),
            "fffd": s.count("�")}


# ---------- 정렬 ----------
# PDF 내부 글자 순서는 HWP 순서와 다를 수 있다(머리말 표가 흐름 끝에 오는 등).
# 그래서 앞으로만 찾지 않고: ① 길고 유일하게 한 번만 나오는 문단을 앵커로 잡고
# ② 나머지는 이웃 앵커 사이 기대 위치에 가장 가까운 출현을 고른다(없으면 퍼지).
ANCHOR_MIN = 12


def occurrences(hay: str, needle: str, limit: int = 50) -> list[int]:
    out, j = [], hay.find(needle)
    while j >= 0 and len(out) < limit:
        out.append(j); j = hay.find(needle, j + 1)
    return out


def expected_pos(i: int, anchors: dict[int, tuple[int, int]], n_blocks: int, n_chars: int) -> int:
    prev = max((k for k in anchors if k < i), default=None)
    nxt = min((k for k in anchors if k > i), default=None)
    if prev is not None and nxt is not None:
        a, b = anchors[prev][1], anchors[nxt][0]
        return (a + b) // 2 if b >= a else a
    if prev is not None:
        return anchors[prev][1]
    if nxt is not None:
        return anchors[nxt][0]
    return int(n_chars * i / max(n_blocks, 1))


def table_cluster(st: Stream, spans: list[tuple[int, int]]) -> list[tuple[int, int]]:
    """칸 출현 중 다수가 모인 쪽을 기준으로, 그 쪽과 이어지는 쪽의 칸만 남긴다(멀리 튄 짧은 칸 제거)."""
    pages = [st.page[s] for s, _ in spans]
    main = max(set(pages), key=pages.count)
    return [sp for sp, p in zip(spans, pages) if abs(p - main) <= 1]


def align(blocks: list[dict], st: Stream) -> list[dict]:
    n = len(blocks)
    anchors: dict[int, tuple[int, int]] = {}
    for i, b in enumerate(blocks):
        if b["type"] != "table" and len(b["text"]) >= ANCHOR_MIN:
            occ = occurrences(st.text, b["text"], 2)
            if len(occ) == 1:
                anchors[i] = (occ[0], occ[0] + len(b["text"]))
    res = []
    for i, b in enumerate(blocks):
        t = b["text"]
        r = {"idx": i, "type": b["type"], "len": len(t), "matched": False}
        if len(t) < MIN_CHARS:
            r["skip"] = True; res.append(r); continue
        if i in anchors:
            r.update(span_info(st, *anchors[i])); r["matched"] = True; r["score"] = 1.0; r["how"] = "anchor"
            res.append(r); continue
        exp = expected_pos(i, anchors, n, len(st.text))
        if b["type"] == "table":
            spans, nonempty = [], 0
            for c in b["cells"]:
                ct = c["text"]
                if not ct:
                    continue
                nonempty += 1
                occ = occurrences(st.text, ct)
                if occ:
                    j = min(occ, key=lambda x: abs(x - exp)); spans.append((j, j + len(ct)))
                elif len(ct) >= 4:
                    lo = max(0, exp - 3 * len(t) - 2000)
                    f = find_fuzzy(st.text[lo: exp + 3 * len(t) + 2000], ct)
                    if f:
                        spans.append((lo + f[0], lo + f[1]))
            if spans:
                kept = table_cluster(st, spans)
                r["cell_match"] = round(len(kept) / nonempty, 3)
                r.update(span_info(st, min(s for s, _ in kept), max(e for _, e in kept)))
                # 칸 단위로 쪽별 상자를 다시 계산(사이 글자가 끼어 상자가 커지는 것 방지)
                by_page: dict[int, list] = {}
                for s, e in kept:
                    for k in range(s, e):
                        by_page.setdefault(st.page[k], []).append(st.box[k])
                r["pages"] = sorted(by_page); r["bbox"] = {p: union(v) for p, v in by_page.items()}
                r["matched"] = r["cell_match"] >= 0.5; r["how"] = "cells"
            else:
                r["cell_match"] = 0.0
        else:
            occ = occurrences(st.text, t)
            if occ:
                j = min(occ, key=lambda x: abs(x - exp))
                r.update(span_info(st, j, j + len(t))); r["matched"] = True; r["score"] = 1.0; r["how"] = "nearest"
            elif len(t) >= 4:
                lo = max(0, exp - 3 * len(t) - 3000)
                f = find_fuzzy(st.text[lo: exp + 3 * len(t) + 3000], t)
                if f:
                    a0, a1 = lo + f[0], lo + f[1]
                elif f := find_fuzzy(st.text, t):
                    a0, a1 = f[0], f[1]
                if f:
                    r.update(span_info(st, a0, a1)); r["matched"] = True; r["score"] = round(f[2], 3); r["how"] = "fuzzy"
        res.append(r)
    return res


def viz(doc_dir: Path, res: list[dict], st: Stream, limit_pages: int = 3) -> None:
    from PIL import ImageDraw
    pdf = pdfium.PdfDocument(str(doc_dir / "doc.pdf"))
    color = {"para": (0, 120, 255), "textbox": (0, 180, 0), "table": (255, 0, 0)}
    for pi in range(min(len(pdf), limit_pages)):
        scale = 1.5
        img = pdf[pi].render(scale=scale).to_pil().convert("RGB")
        d = ImageDraw.Draw(img); h = st.page_sizes[pi][1]
        for r in res:
            bb = r.get("bbox", {}).get(pi)
            if bb:
                x0, y0, x1, y1 = bb
                d.rectangle([x0 * scale, (h - y1) * scale, x1 * scale, (h - y0) * scale], outline=color[r["type"]], width=2)
                d.text((x0 * scale, (h - y1) * scale - 10), str(r["idx"]), fill=color[r["type"]])
        img.save(doc_dir / f"viz_p{pi + 1}.png")
    pdf.close()


def source_of(d: Path) -> Path:
    """문서 폴더의 구조 원본: doc.hwpx 가 있으면 그것, 없으면 doc.hwp(HWP 5.x, 국회 회의록 등)."""
    return d / "doc.hwpx" if (d / "doc.hwpx").exists() else d / "doc.hwp"


def purity_path(raw: Path) -> Path:
    """정렬 정밀도 파일. 기본 data/raw 는 예전처럼 data/purity.json, 다른 원본 폴더는 그 폴더 안에 둔다."""
    return raw.parent / "purity.json" if raw.name == "raw" else raw / "purity.json"


def precision(raw: Path) -> dict:
    """정렬 정밀도: 블록 상자 안에 실제로 있는 PDF 글자와 블록 텍스트의 유사도(0~1).

    결과는 purity_path(raw) 에 [문서, 블록번호, 종류, 글자수, 순도, 유사도] 로 쓴다.
    """
    rows = []
    for f in sorted(raw.glob("*/align.json")):
        d = f.parent
        st, bl = pdf_stream(d / "doc.pdf"), hwp_blocks(source_of(d))
        for r in json.load(open(f))["blocks"]:
            if not r.get("matched"):
                continue
            region = []
            for p, (x0, y0, x1, y1) in r["bbox"].items():
                p = int(p)
                for i, c in enumerate(st.text):
                    if st.page[i] != p:
                        continue
                    bx = st.box[i]; cx, cy = (bx[0] + bx[2]) / 2, (bx[1] + bx[3]) / 2
                    if x0 - 1 <= cx <= x1 + 1 and y0 - 1 <= cy <= y1 + 1:
                        region.append(c)
            reg, t = "".join(region), bl[r["idx"]]["text"]
            pur = len(t) / max(len(reg), 1) if len(reg) >= len(t) else 1.0
            rows.append([d.name, r["idx"], r["type"], len(t), round(pur, 3), round(fuzz.ratio(t, reg) / 100, 3)])
    purity_path(raw).write_text(json.dumps(rows))
    out = {}
    for typ in ("para", "textbox", "table"):
        xs = [x for x in rows if x[2] == typ]
        if xs:
            out[f"{typ}_sim_ge_0.9"] = round(sum(x[5] >= 0.9 for x in xs) / len(xs), 3)
    tot = sum(x[3] for x in rows)
    out["char_weighted_sim_ge_0.9"] = round(sum(x[3] for x in rows if x[5] >= 0.9) / max(tot, 1), 3)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", default="data/raw")
    ap.add_argument("--viz", type=int, default=0)
    a = ap.parse_args()
    docs = sorted(p for p in Path(a.raw).iterdir() if source_of(p).exists() and (p / "doc.pdf").exists())
    summary = []
    for k, d in enumerate(docs):
        try:
            blocks = hwp_blocks(source_of(d))
            st = pdf_stream(d / "doc.pdf")
        except Exception as e:  # 읽기 실패도 결과로 남긴다
            summary.append({"doc": d.name, "error": f"{type(e).__name__}: {e}"[:200]}); continue
        res = align(blocks, st)
        (d / "align.json").write_text(json.dumps({"blocks": res, "health": text_health(st.text)}, ensure_ascii=False))
        if k < a.viz:
            viz(d, res, st)
        scored = [r for r in res if not r.get("skip")]
        tables = [r for r in scored if r["type"] == "table"]
        chars = sum(r["len"] for r in scored)
        summary.append({
            "doc": d.name, "pages": len(st.page_sizes), "blocks": len(scored),
            "block_cov": round(sum(r["matched"] for r in scored) / max(len(scored), 1), 3),
            "char_cov": round(sum(r["len"] for r in scored if r["matched"]) / max(chars, 1), 3),
            "tables": len(tables),
            "table_cov": round(sum(r["matched"] for r in tables) / len(tables), 3) if tables else None,
            "cell_match": round(sum(r["cell_match"] or 0 for r in tables) / len(tables), 3) if tables else None,
            "health": text_health(st.text),
        })
    ok = [s for s in summary if "error" not in s]
    agg = {
        "docs": len(summary), "errors": len(summary) - len(ok),
        "mean_block_cov": round(sum(s["block_cov"] for s in ok) / len(ok), 3),
        "mean_char_cov": round(sum(s["char_cov"] for s in ok) / len(ok), 3),
        "docs_block_cov_ge_0.9": sum(s["block_cov"] >= 0.9 for s in ok),
        "tables_total": sum(s["tables"] for s in ok),
        "mean_cell_match": round(sum(s["cell_match"] for s in ok if s["cell_match"] is not None)
                                 / max(sum(1 for s in ok if s["cell_match"] is not None), 1), 3),
    }
    agg["precision"] = precision(Path(a.raw))
    Path(a.raw, "summary.json").write_text(json.dumps({"agg": agg, "docs": summary}, ensure_ascii=False, indent=1))
    print(json.dumps(agg, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
