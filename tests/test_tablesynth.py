"""합성 표 쪽(D-024): 정답 HTML 의 격자가 빈틈·겹침 없이 맞고, 그림과 정답이 같은 씨앗에서 같게 나온다."""
import hashlib
import json
import random

import pytest

from hanparse_vl.bench import TableParser
from hanparse_vl.charts import pie_spec
from hanparse_vl.tablesynth import make_page, make_table, table_html, usable_fonts


def _grid(html: str) -> list[list[int]]:
    """HTML 표를 격자로 펼쳐 칸마다 덮는 횟수를 센다(1 이어야 한다)."""
    p = TableParser()
    p.feed(html)
    rows = p.tables[0]
    occ: dict[tuple[int, int], int] = {}
    for r, row in enumerate(rows):
        c = 0
        for _, rs, cs in row:
            while occ.get((r, c)):
                c += 1
            for i in range(r, r + rs):
                for j in range(c, c + cs):
                    occ[(i, j)] = occ.get((i, j), 0) + 1
            c += cs
    n_r = max(i for i, _ in occ) + 1
    n_c = max(j for _, j in occ) + 1
    return [[occ.get((i, j), 0) for j in range(n_c)] for i in range(n_r)]


@pytest.mark.parametrize("seed", range(40))
def test_table_grid_has_no_holes_or_overlaps(seed):
    rng = random.Random(seed)
    t = make_table(rng, wide=seed % 2 == 0)
    g = _grid(table_html(t))
    assert len(g) == t["rows"] and len(g[0]) == t["cols"]
    assert all(v == 1 for row in g for v in row)


def test_header_rows_use_th_and_body_td():
    t = make_table(random.Random(3), wide=True)
    lines = table_html(t).splitlines()[1:-1]
    assert all("<td" not in ln for ln in lines[:t["n_head"]])
    assert all("<th" not in ln for ln in lines[t["n_head"]:])


def test_spanned_row_groups_are_listed_for_border_lines():
    """대분류 rowspan 칸의 위아래 경계는 groups 에 있어 반드시 가로선으로 그려진다(D-018 보이는 테두리)."""
    for seed in range(60):
        t = make_table(random.Random(seed), wide=False)
        bounds = {b for g in t["groups"] for b in g}
        for c in t["cells"]:
            if c["r"] >= t["n_head"] and c["rs"] > 1:
                assert c["r"] in bounds and c["r"] + c["rs"] in bounds


def test_page_is_deterministic_and_reads_in_order(tmp_path):
    if not usable_fonts():
        pytest.skip("한글 글꼴 없음")
    a = make_page("tsyn_test_00001", tmp_path, random.Random(7))
    img_a = (tmp_path / "tsyn_test_00001.png").read_bytes()
    b = make_page("tsyn_test_00001", tmp_path, random.Random(7))
    assert json.dumps(a, ensure_ascii=False) == json.dumps(b, ensure_ascii=False)
    assert img_a == (tmp_path / "tsyn_test_00001.png").read_bytes()
    md = a["target_md"]
    assert md.count("<table>") == 1 and "</td>" in md            # 완전한 HTML(닫는 태그 생략 아님)
    head = md.split("<table>")[0]
    assert len(head) < 80                                        # 표 앞에는 제목·단위 줄만


def test_pie_shares_sum_to_100():
    for seed in range(50):
        s = pie_spec(random.Random(seed))
        vals = s["series"][0][1]
        assert len(s["series"]) == 1 and 3 <= len(vals) <= 8 and all(v > 0 for v in vals)
        if "비중" in s["title"] or "구성" in s["title"]:
            assert abs(sum(vals) - 100) < 0.05


def _page(pid, d, long):
    rng = random.Random(int(hashlib.sha1(pid.encode()).hexdigest(), 16))
    return make_page(pid, d, rng, long)


def test_normal_mode_output_is_unchanged_by_long_mode():
    """긴 표 모드를 넣기 전 구현에서 계산한 정답 해시(D-026): 보통 모드는 한 글자도 바뀌지 않는다."""
    import tempfile
    from pathlib import Path
    if not usable_fonts():
        pytest.skip("한글 글꼴 없음")
    with tempfile.TemporaryDirectory() as d:
        r = _page("tsyn_train_00003", Path(d), False)
    assert hashlib.sha256(r["target_md"].encode()).hexdigest()[:16] == "2fc6d73099f0253e"


def test_long_pages_length_and_determinism(tmp_path):
    from PIL import Image
    if not usable_fonts():
        pytest.skip("한글 글꼴 없음")
    pages = [_page(f"tlong_test_{i:05d}", tmp_path, True) for i in range(6)]
    assert any(pages)
    for r in filter(None, pages):
        assert 3000 <= len(r["target_md"]) <= 5500
        m = r["meta"]
        assert 25 <= m["rows"] - m["n_head"] <= 60 and 8 <= m["cols"] - m["n_stub"] <= 16
        w, h = Image.open(tmp_path / f"{r['id']}.png").size
        if m["cols"] >= 11:
            assert w > h                                         # 넓은 표는 가로 쪽
    a = next(r for r in pages if r)
    img_a = (tmp_path / f"{a['id']}.png").read_bytes()
    b = _page(a["id"], tmp_path, True)
    assert json.dumps(a, ensure_ascii=False) == json.dumps(b, ensure_ascii=False)
    assert img_a == (tmp_path / f"{a['id']}.png").read_bytes()


def test_long_grid_has_no_holes_or_overlaps():
    for seed in range(20):
        t = make_table(random.Random(seed), True, long=True)
        g = _grid(table_html(t))
        assert len(g) == t["rows"] and all(v == 1 for row in g for v in row)
