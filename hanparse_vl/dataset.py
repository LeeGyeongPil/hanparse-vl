"""정렬 결과로 쪽 단위 데이터셋을 만든다 (D-005).

  uv run python -m hanparse_vl.dataset [--raw data/raw] [--out data/ds] [--scale 2]

- 문서 단위로 학습/검증/평가를 나눈다: sha1(문서 id) % 10 → 0~7 train, 8 val, 9 test (고정, 누수 없음).
- 쪽 선택: 블록 배정 100% 문서에서, 그 쪽 블록이 모두 한 쪽 안에 있고 정렬 정밀도 0.9 이상인 "깨끗한 쪽"만.
- 쪽마다 두 가지 정답을 쓴다.
  * target_md: 모델이 배울 출력(transcript 보기). 원문 띄어쓰기·자동 번호·제목 표시를 hwpdown 렌더러로 살리고,
    데이터 표는 항상 HTML <table>(병합 칸 rowspan/colspan), 레이아웃 상자(bench.is_layout)는 줄 단위 글로 푼다.
  * elements: 채점용 정답(bench.score 와 같은 형식).
- 그림 자리(D-006): PDF 이미지 객체(쪽 넓이 1% 이상)마다 정답에 `<figure></figure>` 블록을 둔다.
  HWPX 에는 이미지 속 글자가 없으므로, 모델은 그 자리를 그림 블록으로 내고 채점은 그림 블록 안을 글자 비교에서 뺀다.
  위치: 그림 중심이 어떤 블록 상자 안이면 그 블록 뒤, 아니면 위쪽 끝이 그림보다 아래인 첫 블록 앞.
- 데이터 표 구조는 PDF 에 실제로 그려진 테두리에 맞춘다(visual_table.py, D-018). 일부 구간에만 그려진 경계에서
  그려지지 않은 구간의 칸은 합친다(연락처 표의 '담당 부서' 칸 등). --no-visual-tables 로 끈다.
- 숫자 데이터 표 뒤에는 수치로 만든 설명 `<desc>…</desc>` 를 붙인다(describe.py, D-013a).
- 출력: <out>/{train,val,test}.jsonl, <out>/img/<쪽 id>.png, <out>/stats.json
"""
from __future__ import annotations

import argparse, hashlib, json, re
from pathlib import Path

import pypdfium2 as pdfium
import pypdfium2.raw as pdfium_c

import hwpdown
from rapidfuzz.distance import Levenshtein
from hwpdown.ir import Table, TextBox
from hwpdown.render.markdown import RenderOptions, _Renderer
from hwpdown.render.tables import to_html

from .align import block_text, hwp_blocks, norm, purity_path, source_of
from .bench import canon, is_layout
from .collect import ALLOWED
from .describe import describe_table
from .visual_table import locate, page_chars, page_lines, visual_cells


def visual_table(table, pdf, p: int, bbox):
    """PDF p 쪽에 그려진 테두리에 맞춘 표(바꿀 것이 없으면 None)."""
    page = pdf[p]
    tp = page.get_textpage()
    try:
        return visual_cells(table, locate(table.cells, page_chars(tp, bbox)), *page_lines(page, bbox))
    finally:
        tp.close(); page.close()

PAGE_NO = re.compile(r"^[\d\s\-–—]+$")  # 쪽 번호 글상자("- 1 -", "2 - 1")는 화면과 달라 쓰지 않는다
SPLITS = {**{k: "train" for k in range(8)}, 8: "val", 9: "test"}


def split_of(doc_id: str) -> str:
    return SPLITS[int(hashlib.sha1(doc_id.encode()).hexdigest(), 16) % 10]


FIG_MIN = 0.01  # 쪽 넓이 대비 이 비율보다 작은 이미지(글머리 아이콘 등)는 그림으로 보지 않는다
FIGURE = "<figure></figure>"


def page_figures(page) -> tuple[list[list[float]], float]:
    """쪽의 그림 상자 [l, b, r, t](PDF 좌표)와 그림이 덮는 넓이 비율. 다른 그림 안에 든 그림은 뺀다."""
    W, H = page.get_size()
    boxes = []
    for o in page.get_objects(filter=[pdfium_c.FPDF_PAGEOBJ_IMAGE], max_depth=4):
        l, b, r, t = o.get_bounds()
        l, b, r, t = max(l, 0), max(b, 0), min(r, W), min(t, H)
        if r > l and t > b:
            boxes.append([l, b, r, t])
    # 띠로 잘린 이미지를 먼저 합친 뒤 크기로 거른다(가는 띠 하나하나는 1% 미만일 수 있다)
    boxes = [x for x in merge_tiles(boxes) if (x[2] - x[0]) * (x[3] - x[1]) / (W * H) >= FIG_MIN]
    inside = lambda a, o: a is not o and a[0] >= o[0] - 1 and a[1] >= o[1] - 1 and a[2] <= o[2] + 1 and a[3] <= o[3] + 1
    boxes = [a for a in boxes if not any(inside(a, o) for o in boxes)]
    boxes.sort(key=lambda a: (-a[3], a[0]))
    area = sum((r - l) * (t - b) for l, b, r, t in boxes) / (W * H)
    return boxes, round(min(area, 1.0), 4)


def merge_tiles(boxes: list[list[float]], tol: float = 2.0) -> list[list[float]]:
    """한 이미지를 가는 띠 여러 장으로 잘라 넣은 PDF 가 있다(포스터 18조각 등). 좌우 끝이 같고 위아래로 맞닿은
    상자, 또는 위아래 끝이 같고 좌우로 맞닿은 상자를 하나로 합친다."""
    bs = [list(b) for b in boxes]
    merged = True
    while merged:
        merged = False
        for i in range(len(bs)):
            for j in range(i + 1, len(bs)):
                a, b = bs[i], bs[j]
                vert = abs(a[0] - b[0]) <= tol and abs(a[2] - b[2]) <= tol and max(a[1], b[1]) - min(a[3], b[3]) <= tol
                horiz = abs(a[1] - b[1]) <= tol and abs(a[3] - b[3]) <= tol and max(a[0], b[0]) - min(a[2], b[2]) <= tol
                if vert or horiz:
                    bs[i] = [min(a[0], b[0]), min(a[1], b[1]), max(a[2], b[2]), max(a[3], b[3])]
                    del bs[j]; merged = True
                    break
            if merged:
                break
    return bs


def place_figures(blocks: list[list[float]], figs: list[list[float]]) -> list[int]:
    """그림마다 '이 블록 번호 앞에 둔다'는 위치(0..len(blocks)). blocks 는 읽기 순서대로의 상자."""
    pos = []
    for l, b, r, t in figs:
        cx, cy = (l + r) / 2, (b + t) / 2
        host = next((i for i, (bl, bb, br, bt) in enumerate(blocks) if bl <= cx <= br and bb <= cy <= bt), None)
        if host is not None:
            pos.append(host + 1)
        else:
            pos.append(next((i for i, bx in enumerate(blocks) if bx[3] < t), len(blocks)))
    return pos


def block_markdown(doc) -> list[str]:
    """최상위 블록마다 학습 정답 Markdown 조각. hwp_blocks 와 같은 순서·개수."""
    r = _Renderer(doc, RenderOptions(legend=False, table_mode="html", section_marker=False))
    out: list[str] = []
    for sec in doc.sections:
        for b in sec.blocks:
            if isinstance(b, Table):
                cells = [{"text": r.cell_text(c, False).strip()} for c in b.cells]
                el = {"rows": b.rows, "cols": b.cols, "cells": cells}
                if is_layout(el):
                    rows: dict[int, list[str]] = {}
                    for c in sorted(b.cells, key=lambda c: (c.row, c.col)):
                        t = " ".join(r.cell_text(c, False).replace("<br>", " ").split())
                        if t:
                            rows.setdefault(c.row, []).append(t)
                    out.append("\n".join(" ".join(v) for _, v in sorted(rows.items())))
                else:
                    out.append(to_html(b, lambda c: r.cell_text(c, True)))
            elif isinstance(b, TextBox):
                out.append("\n\n".join(t for t in (r.paragraph(x) for x in b.blocks if not isinstance(x, (Table, TextBox))) if t))
            else:
                out.append(r.paragraph(b))
    r.defs.clear()  # 각주 정의는 문서 끝에 모이므로 쪽 정답에서는 뺀다(본문 [^n] 표시는 남는다)
    return out


def _canon_pos(s: str) -> list[int]:
    """canon(s) 의 글자마다 원문 위치."""
    return [i for i, ch in enumerate(s) if canon(ch)]


def trim_to_page(s: str, pt: str, w: int = 20, min_cut: int = 8) -> str:
    """쪽을 넘어가는 문단에서 이 쪽 글자층(canon 된 pt)에 없는 앞뒤 부분을 잘라 낸다.
    w 글자 창(같은 법률 이름이 쪽 안에 되풀이돼도 헷갈리지 않을 길이)이 처음·마지막으로 글자층에 나오는 곳을 경계로 삼고, min_cut 글자 미만 차이(기호 표기 차 등)는 두다."""
    pos = _canon_pos(s)
    c = "".join(s[i] for i in pos)
    if len(c) < 2 * w or c in pt:
        return s
    k = next((k for k in range(len(c) - w + 1) if c[k:k + w] in pt), None)
    j = next((j for j in range(len(c), w - 1, -1) if c[j - w:j] in pt), None)
    if k is None or j is None or j <= k:
        return s
    k = k if k >= min_cut else 0
    j = j if len(c) - j >= min_cut else len(c)
    if k == 0 and j == len(c):
        return s
    return s[pos[k]:pos[j - 1] + 1].strip()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", default="data/raw")
    ap.add_argument("--out", default="data/ds")
    ap.add_argument("--scale", type=float, default=2.0)
    ap.add_argument("--no-visual-tables", action="store_true",
                    help="데이터 표 구조를 PDF 에 그려진 테두리에 맞추지 않는다(D-018 이전 정답)")
    ap.add_argument("--span-check", action="store_true",
                    help="다단 문서용: 문단은 상자 순도 대신 찾은 글자열 일치로 판정하고, 못 찾은 블록이 있어도 "
                         "그 블록 주변 쪽만 뺀다(국회 회의록 등)")
    a = ap.parse_args()
    raw, out = Path(a.raw), Path(a.out)
    (out / "img").mkdir(parents=True, exist_ok=True)
    purity = json.load(open(purity_path(raw)))
    sim = {(d, i): s for d, i, _t, _l, _p, s in purity}
    summary = {d["doc"]: d for d in json.load(open(raw / "summary.json"))["docs"] if "error" not in d}
    files = {s: open(out / f"{s}.jsonl", "w") for s in ("train", "val", "test")}
    stats = {s: {"docs": 0, "pages": 0, "data_tables": 0, "layout_boxes": 0, "figures": 0, "descs": 0,
                 "visual_tables": 0} for s in files}
    for d in sorted(p for p in raw.iterdir() if (p / "align.json").exists()):
        if not a.span_check and summary.get(d.name, {}).get("block_cov") != 1.0:
            continue
        lic = json.loads((d / "meta.json").read_text()).get("license")
        if lic not in ALLOWED:
            continue  # 공공누리 0·1유형이 아니면 쓰지 않는다
        sp = split_of(d.name)
        al = json.load(open(d / "align.json"))["blocks"]
        doc = hwpdown.read(str(source_of(d)))
        blocks, mds = hwp_blocks(source_of(d)), block_markdown(doc)
        if len(blocks) != len(mds):
            continue  # 순서 대응이 깨지면 쓰지 않는다
        objs = [x for sec in doc.sections for x in sec.blocks]
        rend = _Renderer(doc, RenderOptions(legend=False, table_mode="html", section_marker=False))
        by_page: dict[int, list] = {}
        for r in al:
            if r.get("skip") or not r.get("matched"):
                continue
            for p in r["bbox"]:
                by_page.setdefault(int(p), []).append(r)
        unsafe: set[int] = set()
        if a.span_check:  # 못 찾은 블록이 들어갔을 수 있는 쪽(앞뒤로 찾은 블록의 쪽 사이)은 쓰지 않는다
            found = [(i, r["pages"]) for i, r in enumerate(al) if r.get("matched")]
            for i, r in enumerate(al):
                if r.get("skip") or r.get("matched"):
                    continue
                before = [pg for j, pg in found if j < i]; after = [pg for j, pg in found if j > i]
                lo = before[-1][-1] if before else 0
                hi = after[0][0] if after else 10 ** 6
                unsafe.update(range(lo, min(hi, lo + 50) + 1))

        def ok(r) -> bool:
            if len(r["pages"]) != 1:
                return False
            if a.span_check and r["type"] != "table":
                return r.get("score", 0) >= 0.9  # 찾은 글자열 일치(anchor·nearest = 1.0)
            return sim.get((d.name, r["idx"]), 0) >= 0.9

        pdf, used = pdfium.PdfDocument(str(d / "doc.pdf")), 0
        for p, rs in sorted(by_page.items()):
            if p in unsafe or not all(ok(r) for r in rs):
                continue
            items = []  # (상자, 채점 요소, 학습 정답 조각)
            pt = canon(pdf[p].get_textpage().get_text_range()) if a.span_check else ""
            for r in rs:
                b = blocks[r["idx"]]
                if b["type"] != "table" and PAGE_NO.match(mds[r["idx"]] or "-"):
                    continue
                md = mds[r["idx"]]
                if b["type"] == "table":
                    el = {"type": "table", "rows": b["rows"], "cols": b["cols"], "cells": b["cells"]}
                    el["layout"] = is_layout(el)
                    stats[sp]["layout_boxes" if el["layout"] else "data_tables"] += 1
                    if not el["layout"] and not a.no_visual_tables and isinstance(objs[r["idx"]], Table):
                        nt = visual_table(objs[r["idx"]], pdf, p, r["bbox"][str(p)])
                        if nt is not None:  # 보이지 않는 테두리로 나뉜 칸을 합친 구조(D-018)
                            el["cells"] = [{"r": c.row, "c": c.col, "rs": c.row_span, "cs": c.col_span,
                                            "text": norm("".join(block_text(x) for x in c.blocks))} for c in nt.cells]
                            md = to_html(nt, lambda c: rend.cell_text(c, True))
                            stats[sp]["visual_tables"] += 1
                    desc = "" if el["layout"] else describe_table(el)
                    if desc:  # 숫자 데이터 표 바로 뒤 설명(D-013a)
                        el["desc"] = desc; md = f"{md}\n\n<desc>{desc}</desc>"; stats[sp]["descs"] += 1
                else:
                    el = {"type": "para", "text": b["text"]}
                    if a.span_check:  # 쪽을 넘어가는 문단은 이 쪽에 보이는 부분만
                        el["text"], md = trim_to_page(b["text"], pt), trim_to_page(md, pt)
                items.append((r["bbox"][str(p)], el, md))
            if a.span_check:  # 마지막 확인: 쪽 정답 글이 그 쪽 PDF 글자층과 맞아야 한다(되풀이 명단이 엉뚱한 쪽에 붙는 경우 등)
                gt = canon("".join(e["text"] if e["type"] == "para" else "".join(c["text"] for c in e["cells"])
                                   for _, e, _ in items))
                if 1 - Levenshtein.distance(gt, pt) / max(len(gt), len(pt), 1) < 0.9:
                    stats[sp]["rejected_pages"] = stats[sp].get("rejected_pages", 0) + 1
                    continue
            figs, area = page_figures(pdf[p])
            for k, at in sorted(zip(range(len(figs)), place_figures([x[0] for x in items], figs)),
                                key=lambda x: (x[1], x[0]), reverse=True):
                items.insert(at, (figs[k], {"type": "figure", "bbox": [round(v, 1) for v in figs[k]]}, FIGURE))
            stats[sp]["figures"] += len(figs)
            pid = f"{d.name}_p{p + 1}"
            img = out / "img" / f"{pid}.png"
            if not img.exists():
                pdf[p].render(scale=a.scale).to_pil().convert("RGB").save(img)
            files[sp].write(json.dumps({"id": pid, "doc": d.name, "page": p + 1, "split": sp,
                                        "image": f"img/{pid}.png", "image_area": area,
                                        "target_md": "\n\n".join(m for _, _, m in items if m),
                                        "elements": [e for _, e, _ in items]}, ensure_ascii=False) + "\n")
            stats[sp]["pages"] += 1; used += 1
        pdf.close()
        if used:
            stats[sp]["docs"] += 1
    for f in files.values():
        f.close()
    (out / "stats.json").write_text(json.dumps(stats, ensure_ascii=False, indent=1))
    print(json.dumps(stats, ensure_ascii=False))


if __name__ == "__main__":
    main()
