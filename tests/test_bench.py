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
