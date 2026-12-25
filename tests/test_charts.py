"""차트 → 표(D-012): 표에서 차트 데이터 뽑기, 정답 형식, 수치 일치 채점."""
from hanparse_vl.bench import chart_score
from hanparse_vl.charts import chart_data, num, same_scale, target

EL = {"type": "chart", "kind": "group", "labels": True, "title": "", "corner": "구분",
      "cats": ["2024년", "2025년"], "series": [["수출", [1250.0, 1310.5]], ["수입", [980.0, 1002.0]]]}


def _cell(r, c, t, rs=1, cs=1):
    return {"r": r, "c": c, "rs": rs, "cs": cs, "text": t}


def test_num_reads_numbers_with_units_and_signs():
    assert num("1,234") == 1234 and num("△3.5") == -3.5 and num("12.3%") == 12.3
    assert num("직접 의료비 합계") is None and num("") is None


def test_chart_data_from_table_with_merged_header():
    e = {"rows": 4, "cols": 3, "cells": [_cell(0, 0, "구분", rs=2), _cell(0, 1, "수출액(억불)", cs=2),
         _cell(1, 1, "전년"), _cell(1, 2, "금년"), _cell(2, 0, "미국"), _cell(2, 1, "1,055"), _cell(2, 2, "1,768"),
         _cell(3, 0, "중국"), _cell(3, 1, "1,367"), _cell(3, 2, "1,985")]}
    d = chart_data(e)
    assert d["cats"] == ["미국", "중국"]
    assert d["series"] == [["수출액(억불) 전년", [1055.0, 1367.0]], ["수출액(억불) 금년", [1768.0, 1985.0]]]


def test_same_scale_drops_invisible_categories_and_schedules():
    d = {"corner": "구분", "cats": ["실적", "순위"], "series": [["미국", [1768.0, 1.0]]]}
    assert same_scale(d, 4) is None  # 남는 범주가 1개뿐
    assert same_scale({"corner": "시간", "cats": ["10:30~10:35", "10:35~11:00"], "series": [["분", [5.0, 25.0]]]}, 4) is None


def test_exact_answer_scores_full_in_either_orientation():
    md = target("", "구분", EL["cats"], EL["series"], 1)
    assert chart_score(md, EL) == 1.0
    flipped = ("<figure><table><tr><th>구분</th><th>2024년</th><th>2025년</th></tr>"
               "<tr><td>수출</td><td>1,250</td><td>1,310.5</td></tr><tr><td>수입</td><td>980</td><td>1,002</td></tr></table></figure>")
    assert chart_score(flipped, EL) == 1.0


def test_values_outside_tolerance_and_missing_table_score_zero():
    wrong = target("", "구분", EL["cats"], [["수출", [1300.0, 1400.0]], ["수입", [980.0, 1002.0]]], 1)
    assert chart_score(wrong, EL) == 0.5
    assert chart_score("<figure>막대 차트</figure>", EL) == 0.0
    no_labels = {**EL, "labels": False}  # 눈금으로 읽는 차트는 5% 까지 허용
    assert chart_score(target("", "구분", EL["cats"], [["수출", [1300.0, 1360.0]], ["수입", [1000.0, 1040.0]]], 0), no_labels) == 1.0


def test_usable_fonts_skip_blank_rendering():
    import pytest
    pytest.importorskip("matplotlib")
    from hanparse_vl.charts import usable_fonts
    import matplotlib.pyplot as plt, numpy as np
    from hanparse_vl.charts import _draws
    for name in usable_fonts():
        assert all(_draws(plt, np, name, s, d) for d in (110, 150) for s in (8, 12))


def test_line_chart_has_category_ticks(tmp_path, monkeypatch):
    import pytest, random
    pytest.importorskip("matplotlib")
    import matplotlib.figure
    from hanparse_vl import charts
    seen = []
    orig = matplotlib.figure.Figure.savefig
    def spy(self, *a, **k):
        seen.append([t.get_text() for ax in self.axes for t in ax.get_xticklabels()])
        return orig(self, *a, **k)
    monkeypatch.setattr(matplotlib.figure.Figure, "savefig", spy)
    spec = {"cats": ["서울", "부산", "대구"], "series": [["인구", [3.0, 2.0, 1.0]]], "title": "", "corner": "지역"}
    for seed in range(40):
        d = charts.render(spec, tmp_path / f"{seed}.png", random.Random(seed))
        if d["kind"] == "line":
            assert seen[-1] == ["서울", "부산", "대구"]
            return
    pytest.fail("no line chart drawn")


def test_render_picks_font_covering_hanja(tmp_path):
    import pytest, random
    pytest.importorskip("matplotlib")
    import matplotlib.pyplot as plt
    from hanparse_vl.charts import covers, render, usable_fonts
    if not any(covers(f, "上") for f in usable_fonts()):
        pytest.skip("no installed font with Hanja")
    spec = {"cats": ["上半期", "下半期"], "series": [["매출", [1.0, 2.0]]], "title": "", "corner": "구분"}
    for seed in range(12):
        render(spec, tmp_path / f"{seed}.png", random.Random(seed))
        assert covers(plt.rcParams["font.family"][0], "上半期下半期")


def test_fits_picks_series_for_each_kind():
    from hanparse_vl.charts import fits
    one = {"cats": ["가", "나", "다"], "series": [["a", [1.0, 2.0, 3.0]]], "corner": "구분"}
    two = {"cats": ["가", "나"], "series": [["a", [1.0, -2.0]], ["b", [3.0, 4.0]]], "corner": "구분"}
    assert fits(one, "group") is None and fits(one, "stack") is None
    assert fits(one, "line")["series"] == one["series"]
    assert fits(two, "group") is not None
    assert fits(two, "stack") is None  # 음수가 있으면 누적 막대는 그리지 않는다
    assert fits(two, "pie") is None    # 첫 계열에 음수
    assert len(fits({**two, "series": two["series"][::-1]}, "pie")["series"]) == 1


def test_real_pool_refuses_test_split(tmp_path):
    import pytest
    from hanparse_vl.charts import real_pool
    with pytest.raises(ValueError):
        real_pool(tmp_path, "test")


def test_kind_set_cycles_kinds_and_forces_labels(tmp_path):
    import json, pytest
    pytest.importorskip("matplotlib")
    from hanparse_vl.charts import kind_set
    st = kind_set(tmp_path, ["group", "line", "stack", "pie"], 8, 0, tag="t_", no_labels_frac=1.0)
    assert st["train"]["labels"] == 0
    rows = [json.loads(l) for l in open(tmp_path / "train.jsonl")]
    assert [r["elements"][0]["kind"] for r in rows] == ["group", "line", "stack", "pie"] * 2
    assert all(r["id"].startswith("t_") for r in rows)
    assert all(len(r["elements"][0]["series"]) >= 2 for r in rows if r["elements"][0]["kind"] in ("group", "stack"))


def test_kind_set_pie_legacy_ids_and_seeds_unchanged(tmp_path):
    import hashlib, json, random, pytest
    pytest.importorskip("matplotlib")
    from hanparse_vl.charts import kind_set, pie_spec, plain_glyphs
    kind_set(tmp_path, "pie", 3, 0)
    rows = [json.loads(l) for l in open(tmp_path / "train.jsonl")]
    assert [r["id"] for r in rows] == ["pie_train_00000", "pie_train_00001", "pie_train_00002"]
    for r in rows:
        spec = plain_glyphs(pie_spec(random.Random(int(hashlib.sha1(r["id"].encode()).hexdigest(), 16))))
        assert r["elements"][0]["cats"] == spec["cats"] and r["doc"] == r["id"]


def test_chart_score_ignores_table_with_zero_span_cells():
    from hanparse_vl.bench import chart_score
    el = {"cats": ["1월", "2월"], "series": [["건수", [10, 20]]], "labels": True}
    broken = '<table><tr><td colspan="0" rowspan="0">가</td></tr></table>'
    good = "<table><tr><td>월</td><td>건수</td></tr><tr><td>1월</td><td>10</td></tr><tr><td>2월</td><td>20</td></tr></table>"
    assert chart_score(broken, el) == 0.0
    assert chart_score(broken + good, el) == 1.0


def test_table_parser_survives_unclosed_span_quote():
    from hanparse_vl.bench import TableParser
    tp = TableParser(); tp.feed('<table><tr><td colspan="2>가</td></tr>\n<tr><td rowspan="2">나</td><td colspan="">다</td><td colspan="x">라</td></tr></table>')
    assert tp.tables[0][0][0][1:] == (1, 2)          # 앞쪽 숫자만 읽음
    tp = TableParser(); tp.feed('<table><tr><td rowspan="3" colspan="2">가</td><td colspan="">나</td><td colspan="x">다</td></tr></table>')
    assert [c[1:] for c in tp.tables[0][0]] == [(3, 2), (1, 1), (1, 1)]
