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
