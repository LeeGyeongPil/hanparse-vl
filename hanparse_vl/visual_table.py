"""보이는 테두리 기준으로 표 구조 맞추기 (D-018).

HWP 표는 보이지 않는 테두리로 칸을 나눠 두는 일이 많다. 예: 연락처 표에서 '담당 부서' 칸은 화면에서 두 줄을 차지하지만
HWP 에는 '담당 부서' 칸과 그 아래 빈 칸으로 나뉘어 있다. 이미지만 보는 모델에게 이 차이는 보이지 않으므로,
정답 구조를 PDF 에 실제로 그려진 선에 맞춘다.

규칙: 한 경계(행 r|r+1 또는 열 c|c+1)가 표 안의 **일부 구간에만** 그려져 있으면, 그려지지 않은 구간의 두 칸은 한 칸이다
(작성자가 일부러 지운 테두리). 경계가 **어디에도** 그려져 있지 않으면(가로줄만 있는 통계표의 열 경계 등) 그대로 둔다 —
여백으로 칸이 나뉘어 보이기 때문이다.

필요한 위치 정보:
- 칸 위치: HWP 칸 글자를 그 표 상자 안 PDF 글자층에서 순서대로 찾아 글자 상자를 합친다(빈 칸은 위치 없음).
- 행 띠·열 띠: 한 행(열)에만 걸친 칸들의 글자 상자 범위. 띠를 모르는 경계는 판단하지 않는다.
- 선: 표 상자 안 경로 객체의 직선 조각(획 또는 두께 2.5pt 이하로 칠한 사각형).
합친 칸 무리가 직사각형이 아니면 그 무리는 합치지 않는다.
"""
from __future__ import annotations

import ctypes
from dataclasses import replace

import pypdfium2.raw as pdfium_c

from hwpdown.ir import Cell, Table

from .align import block_text, norm

Box = tuple[float, float, float, float]  # (왼, 아래, 오른, 위) PDF 좌표(아래가 0)


def page_lines(page, bbox: Box, pad: float = 3.0) -> tuple[list[tuple[float, float, float]], list[tuple[float, float, float]]]:
    """표 상자 안의 가로선 (x0, x1, y) 과 세로선 (y0, y1, x)."""
    L, B, R, T = bbox[0] - pad, bbox[1] - pad, bbox[2] + pad, bbox[3] + pad
    hs, vs = [], []

    def add(x0, y0, x1, y1):
        if abs(y0 - y1) < 0.8 and abs(x1 - x0) > 0.2:  # 점선은 아주 짧은 조각 수백 개로 그려진다
            y = (y0 + y1) / 2
            if B <= y <= T:
                hs.append((max(min(x0, x1), L), min(max(x0, x1), R), y))
        elif abs(x0 - x1) < 0.8 and abs(y1 - y0) > 0.2:
            x = (x0 + x1) / 2
            if L <= x <= R:
                vs.append((max(min(y0, y1), B), min(max(y0, y1), T), x))

    for o in page.get_objects():
        if o.type != pdfium_c.FPDF_PAGEOBJ_PATH:
            continue
        l, b, r, t = o.get_bounds()
        if r < L or l > R or t < B or b > T:
            continue
        fill, stroke = ctypes.c_int(), ctypes.c_int()
        pdfium_c.FPDFPath_GetDrawMode(o.raw, ctypes.byref(fill), ctypes.byref(stroke))
        if not stroke.value:
            if fill.value and (r - l <= 2.5 or t - b <= 2.5):  # 가는 칠 사각형 = 선(점이면 더 긴 쪽 방향)
                if r - l <= t - b:
                    add((l + r) / 2, b, (l + r) / 2, t)
                else:
                    add(l, (b + t) / 2, r, (b + t) / 2)
            continue
        m = o.get_matrix()
        pts, start = [], None
        for i in range(pdfium_c.FPDFPath_CountSegments(o.raw)):
            s = pdfium_c.FPDFPath_GetPathSegment(o.raw, i)
            x, y = ctypes.c_float(), ctypes.c_float()
            pdfium_c.FPDFPathSegment_GetPoint(s, ctypes.byref(x), ctypes.byref(y))
            px, py = m.a * x.value + m.c * y.value + m.e, m.b * x.value + m.d * y.value + m.f
            kind = pdfium_c.FPDFPathSegment_GetType(s)
            if kind == pdfium_c.FPDF_SEGMENT_MOVETO or not pts:
                start = (px, py)
            elif kind == pdfium_c.FPDF_SEGMENT_LINETO:
                add(pts[-1][0], pts[-1][1], px, py)
            pts.append((px, py))
            if pdfium_c.FPDFPathSegment_GetClose(s) and start:
                add(px, py, *start)
    return hs, vs


def page_chars(textpage, bbox: Box, pad: float = 2.0) -> list[tuple[str, Box]]:
    """표 상자 안 글자(공백 제외)와 글자 상자, 글자층 순서."""
    L, B, R, T = bbox[0] - pad, bbox[1] - pad, bbox[2] + pad, bbox[3] + pad
    out = []
    for i in range(textpage.count_chars()):
        ch = textpage.get_text_range(i, 1)
        if not ch or ch.isspace():
            continue
        try:
            l, b, r, t = textpage.get_charbox(i)
        except Exception:
            continue
        cx, cy = (l + r) / 2, (b + t) / 2
        if L <= cx <= R and B <= cy <= T:
            out.append((norm(ch), (l, b, r, t)))
    return out


def locate(cells: list[Cell], chars: list[tuple[str, Box]]) -> dict[int, Box]:
    """칸 번호 → 글자 상자. HWP 칸 순서대로 글자층에서 찾는다(앞에서 못 찾으면 처음부터, 그래도 없으면 앞 8글자)."""
    s = "".join(c for c, _ in chars)
    idx = [i for i, (c, _) in enumerate(chars) for _ in c]  # 정규화로 글자 수가 바뀌어도 상자를 따라가게
    pos, out = 0, {}
    for k, cell in enumerate(cells):
        t = norm("".join(block_text(x) for x in cell.blocks))
        if not t:
            continue
        hit = -1
        for cand in (t, t[:8]):
            hit = s.find(cand, pos)
            if hit < 0:
                hit = s.find(cand)
            if hit >= 0:
                t = cand
                break
        if hit < 0:
            continue
        bs = [chars[idx[j]][1] for j in range(hit, hit + len(t))]
        out[k] = (min(b[0] for b in bs), min(b[1] for b in bs), max(b[2] for b in bs), max(b[3] for b in bs))
        if len(t) > 1:
            pos = hit + len(t)
    return out


def _bands(cells: list[Cell], boxes: dict[int, Box], n: int, axis: str) -> list[tuple[float, float] | None]:
    """행(axis='r', y 범위 아래·위) 또는 열(axis='c', x 범위 왼·오른) 띠. 한 행(열)에만 걸친 칸만 쓴다."""
    out: list[list[float] | None] = [None] * n
    for k, c in enumerate(cells):
        if k not in boxes:
            continue
        i, span = (c.row, c.row_span) if axis == "r" else (c.col, c.col_span)
        if span != 1 or i >= n:
            continue
        lo, hi = (boxes[k][1], boxes[k][3]) if axis == "r" else (boxes[k][0], boxes[k][2])
        out[i] = [lo, hi] if out[i] is None else [min(out[i][0], lo), max(out[i][1], hi)]
    return [tuple(b) if b else None for b in out]


def _drawn(segs, lo: float, hi: float, band: tuple[float, float], tol: float = 1.5) -> bool:
    """lo~hi 사이 위치의 선 조각들이, 경계를 따라 그 칸의 글자 띠(band)와 합쳐서 0.5pt 넘게 겹치는가.
    점선은 0.5pt 남짓한 조각 수백 개라 조각마다가 아니라 겹친 길이의 합으로 본다."""
    cover = sum(max(0.0, min(b, band[1]) - max(a, band[0])) for a, b, p in segs if lo - tol <= p <= hi + tol)
    return cover > 0.5


def visual_cells(table: Table, boxes: dict[int, Box], hs, vs) -> Table | None:
    """보이는 테두리에 맞춘 새 표. 바꿀 것이 없으면 None."""
    rows = max([table.rows] + [c.row + c.row_span for c in table.cells])
    cols = max([table.cols] + [c.col + c.col_span for c in table.cells])
    owner: dict[tuple[int, int], int] = {}
    for k, c in enumerate(table.cells):
        for dr in range(c.row_span):
            for dc in range(c.col_span):
                owner[(c.row + dr, c.col + dc)] = k
    rb, cb = _bands(table.cells, boxes, rows, "r"), _bands(table.cells, boxes, cols, "c")
    parent = list(range(len(table.cells)))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    pairs = []
    for r in range(rows - 1):  # 행 경계 r|r+1: 위 행 띠 아래쪽 ~ 아래 행 띠 위쪽 사이의 가로선
        if not rb[r] or not rb[r + 1] or rb[r + 1][1] >= rb[r][0] + 1.0:
            continue
        marks = []
        for c in range(cols):
            a, b = owner.get((r, c)), owner.get((r + 1, c))
            if a is None or b is None or a == b or not cb[c]:
                continue
            marks.append((a, b, _drawn(hs, rb[r + 1][1], rb[r][0], cb[c])))
        if any(m[2] for m in marks):
            pairs += [(a, b) for a, b, d in marks if not d]
    for c in range(cols - 1):  # 열 경계 c|c+1
        if not cb[c] or not cb[c + 1] or cb[c + 1][0] <= cb[c][1] - 1.0:
            continue
        marks = []
        for r in range(rows):
            a, b = owner.get((r, c)), owner.get((r, c + 1))
            if a is None or b is None or a == b or not rb[r]:
                continue
            marks.append((a, b, _drawn(vs, cb[c][1], cb[c + 1][0], rb[r])))
        if any(m[2] for m in marks):
            pairs += [(a, b) for a, b, d in marks if not d]
    if not pairs:
        return None
    for a, b in pairs:
        parent[find(a)] = find(b)
    groups: dict[int, list[int]] = {}
    for k in range(len(table.cells)):
        groups.setdefault(find(k), []).append(k)
    new = []
    for ks in groups.values():
        cs = [table.cells[k] for k in ks]
        r0, c0 = min(c.row for c in cs), min(c.col for c in cs)
        r1, c1 = max(c.row + c.row_span for c in cs), max(c.col + c.col_span for c in cs)
        if len(ks) > 1 and sum(c.row_span * c.col_span for c in cs) == (r1 - r0) * (c1 - c0):
            cs.sort(key=lambda c: (c.row, c.col))
            blocks = [x for c in cs if norm("".join(block_text(y) for y in c.blocks)) for x in c.blocks]
            new.append(Cell(row=r0, col=c0, row_span=r1 - r0, col_span=c1 - c0, blocks=blocks))
        else:
            new += cs  # 직사각형이 아니면 합치지 않는다
    if len(new) == len(table.cells):
        return None
    new.sort(key=lambda c: (c.row, c.col))
    return replace(table, cells=new)
