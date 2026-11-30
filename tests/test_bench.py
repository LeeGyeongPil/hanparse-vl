"""채점기 단위 테스트: 정답을 그대로 넣으면 1.0, 구조를 깨면 점수가 내려가야 한다."""
from hanparse_vl.bench import TableParser, canon, md_tables_to_html, plain, teds


def parse(html: str):
    p = TableParser(); p.feed(html); return p.tables[0]


GT = [[("구분", 2, 1), ("2025년", 1, 2)], [("상반기", 1, 1), ("하반기", 1, 1)]]
GT_HTML = '<table><tr><td rowspan="2">구분</td><td colspan="2">2025년</td></tr><tr><td>상반기</td><td>하반기</td></tr></table>'


def test_teds_identical_is_one():
    assert teds(parse(GT_HTML), GT) == 1.0


def test_teds_drops_when_merge_lost():
    flat = "<table><tr><td>구분</td><td>2025년</td><td></td></tr><tr><td></td><td>상반기</td><td>하반기</td></tr></table>"
    assert teds(parse(flat), GT) < 0.9


def test_teds_drops_on_wrong_cell_text():
    wrong = GT_HTML.replace("하반기", "하반가")
    assert 0.8 < teds(parse(wrong), GT) < 1.0


def test_markdown_pipe_table_is_scored_as_table():
    md = "| a | b |\n|---|---|\n| 1 | 2 |"
    t = parse(md_tables_to_html(md))
    assert [[c[0] for c in r] for r in t] == [["a", "b"], ["1", "2"]]


def test_plain_keeps_angle_bracket_titles_and_drops_real_tags():
    assert plain("<비대면 진료 보고>\n<table><tr><td>가</td></tr></table>") == canon("<비대면진료보고>가")


def test_plain_drops_page_number_line():
    assert plain("본문\n- 3 -\n") == "본문"


def cells(n_rows, n_cols, filled=None):
    out = [{"r": r, "c": c, "rs": 1, "cs": 1, "text": "x"} for r in range(n_rows) for c in range(n_cols)]
    if filled is not None:
        for k, c in enumerate(out):
            c["text"] = "x" if k < filled else ""
    return out


def test_is_layout_structure_rule():
    from hanparse_vl.bench import is_layout
    assert is_layout({"rows": 1, "cols": 1, "cells": cells(1, 1)})            # 제목 상자
    assert is_layout({"rows": 1, "cols": 6, "cells": cells(1, 6)})            # 머리말 줄
    assert is_layout({"rows": 3, "cols": 3, "cells": cells(3, 3, filled=4)})  # 칸 대부분 빈 소형
    assert not is_layout({"rows": 3, "cols": 3, "cells": cells(3, 3)})        # 데이터 표


def test_para_positions_repeated_rows_keep_order():
    from hanparse_vl.bench import para_positions
    rows = ["가나다라마바사아", "자차카타파하가나", "가나다라마바사아", "자차카타파하가나"]
    pt = "".join(rows)
    pos = para_positions(rows, pt)
    assert [p for _, p in pos] == sorted(p for _, p in pos)
    assert len(pos) == 4


def test_para_positions_fuzzy_and_short():
    from hanparse_vl.bench import para_positions
    pos = para_positions(["짧다", "대한민국정부수립기념", "서울특별시청사앞광장"], "서울특별시청사앞광장대한민국정부수립기념식")
    assert [k for k, _ in pos] == [1, 2] and pos[0][1] > pos[1][1]


def test_para_positions_row_spanning_duplicates():
    from hanparse_vl.bench import para_positions
    # 같은 이름 목록을 줄 경계만 다르게 두 번: 둘째 목록의 줄이 첫 목록의 줄 경계에 걸쳐서도 나타난다
    names = ["가나", "다라", "마바", "사아", "자차", "카타", "파하", "거너"]
    v1 = ["".join(names[i:i + 4]) for i in (0, 4)]
    v2 = ["".join(names[i:i + 4]) for i in (1,)] + ["".join(names[5:8])]
    paras = v1 + ["반대의원목록"] + v2
    pos = para_positions(paras, "".join(paras))
    assert [p for _, p in pos] == sorted(p for _, p in pos)


def test_para_positions_fuzzy_repeats_use_nearby_match():
    from hanparse_vl.bench import para_positions
    sig = "(2022.1.14.서일준김승수김용판박진양금희외10인)"
    paras = []
    for i in range(4):
        paras += [f"법률안제{i}호일부개정법률안대표발의", sig]
    pt = "".join(p.replace("(", "[") for p in paras)  # 괄호가 달라 똑같은 글은 없다
    pos = para_positions(paras, pt)
    assert [p for _, p in pos] == sorted(p for _, p in pos)


def test_para_positions_still_catches_column_swap():
    from hanparse_vl.bench import para_positions
    left = [f"왼쪽단문단{i}번째내용입니다" for i in range(5)]
    right = [f"오른쪽단문단{i}번째내용입니다" for i in range(5)]
    pos = para_positions(left + right, "".join(right + left))  # 오른쪽 단을 먼저 읽음
    ps = [p for _, p in pos]
    assert len(ps) == 10 and ps[:5] > ps[5:] and min(ps[:5]) > max(ps[5:])


def test_compact_tables_round_trip_keeps_structure():
    from hanparse_vl.bench import TableParser, compact_tables, expand_tables
    full = '<table>\n<tr><th rowspan="2">A</th><th>B<br>b</th></tr>\n<tr><td>c</td></tr>\n</table>'
    short = compact_tables(full)
    assert "</td>" not in short and "</tr>" not in short and short.count("\n<tr") == 2

    def parse(x):
        p = TableParser(); p.feed(x); return p.tables
    assert parse(short) == parse(full) == parse(expand_tables(short))
    assert expand_tables(short).replace("\n", "") == full.replace("\n", "")
