from hwpdown.ir import Cell, Paragraph, Run, Table

from hanparse_vl.visual_table import visual_cells


def cell(r, c, text):
    return Cell(row=r, col=c, blocks=[Paragraph(runs=[Run(text=text)])] if text else [])


def contact_table():
    """화면에서는 2행, '담당 부서'·부서 이름 칸이 두 행을 차지하는 연락처 표(HWP 에는 2x4 칸)."""
    texts = [["담당부서", "국무조정실", "책임자", "과장"], ["", "공직복무관리관실", "담당자", "서기관"]]
    t = Table(rows=2, cols=4, cells=[cell(r, c, texts[r][c]) for r in range(2) for c in range(4)])
    xs = [(10, 40), (60, 120), (140, 170), (190, 220)]
    ys = [(80, 90), (60, 70)]  # 위 행이 y 가 크다(PDF 좌표)
    boxes = {k: (xs[k % 4][0], ys[k // 4][0], xs[k % 4][1], ys[k // 4][1]) for k in range(8) if texts[k // 4][k % 4]}
    return t, boxes


def test_partial_row_rule_merges_undrawn_columns():
    t, boxes = contact_table()
    hs = [(130, 230, 75)]                                      # 행 경계는 오른쪽 두 열에만 그려져 있다
    vs = [(55, 95, 50), (55, 95, 130), (55, 95, 180)]          # 열 경계는 모두 그려져 있다
    nt = visual_cells(t, boxes, hs, vs)
    spans = {(c.row, c.col): (c.row_span, c.col_span) for c in nt.cells}
    assert spans[(0, 0)] == (2, 1) and spans[(0, 1)] == (2, 1) and spans[(0, 2)] == (1, 1)
    assert len(nt.cells) == 6


def test_dotted_boundary_counts_as_drawn():
    t, boxes = contact_table()
    dots = [(y, y + 0.5, 50) for y in range(55, 95)]           # 0.5pt 점 조각으로 그린 세로선
    hs = [(130, 230, 75)]
    nt = visual_cells(t, boxes, hs, dots + [(55, 95, 130), (55, 95, 180)])
    assert all(c.col_span == 1 for c in nt.cells)


def test_never_drawn_boundary_is_kept():
    t, boxes = contact_table()
    vs = [(55, 95, 50), (55, 95, 130), (55, 95, 180)]
    assert visual_cells(t, boxes, [], vs) is None              # 행 경계가 어디에도 없으면(여백으로 나뉨) 그대로
