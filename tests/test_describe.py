"""표·차트 설명(D-013): 규칙 생성 문장, 조사, 사실 정확도, 전사 채점에서 빼기."""
import json

from hanparse_vl import bench
from hanparse_vl.describe import describe_data, fact_score, josa, ro

D = {"cats": ["2023년", "2024년", "2025년"], "series": [["수출액(억불)", [1000.0, 1200.0, 1300.0]]]}
EL = {"type": "chart", "kind": "line", "labels": True, "title": "", "corner": "구분", **D}


def test_josa_reads_word_before_parentheses_and_numbers():
    assert josa("수출액(억불)", "은", "는") == "수출액(억불)은" and josa("인구(천명)", "은", "는") == "인구(천명)는"
    assert ro("1,300") == "1,300으로" and ro("52") == "52로" and ro("3") == "3으로"


def test_description_states_max_min_and_trend():
    t = describe_data(D)
    assert t.startswith("수출액(억불)은 2025년이 1,300으로 가장 크고, 2023년이 1,000으로 가장 작다.")
    assert "2023년 1,000에서 2025년 1,300으로 300(30.0%) 늘었다." in t


def test_total_category_is_not_the_maximum():
    t = describe_data({"cats": ["계", "서울", "부산"], "series": [["인원", [30.0, 20.0, 10.0]]]})
    assert "서울이 20으로 가장 크고" in t


def test_fact_score_counts_numbers_not_names():
    good = f"<desc>{describe_data(D)}</desc>"
    n, claims, ok = fact_score(good, [EL])
    assert n == 1 and claims == ok and claims >= 5
    bad = "<desc>2025년이 1,500으로 가장 크다.</desc>"
    assert fact_score(bad, [EL]) == (1, 1, 0)


def test_desc_is_removed_before_text_scoring(tmp_path, monkeypatch):
    monkeypatch.setattr(bench, "BL", tmp_path)
    page = {"id": "p1", "doc": "d", "page": 1, "image": "", "image_area": 0.0, "kind": "text",
            "elements": [{"type": "para", "text": "본문 문장입니다"}]}
    (tmp_path / "gt_dev.json").write_text(json.dumps([page], ensure_ascii=False))
    out = tmp_path / "pred" / "m"; out.mkdir(parents=True)
    (out / "p1.md").write_text("본문 문장입니다\n\n<desc>설명 1,000</desc>")
    bench.score("m", gset="dev")
    agg = json.loads((out / "_score_dev.json").read_text())["agg"]
    assert agg["text_1mCER"] == 1.0 and agg["desc_written"] == 1 and agg["desc_fact_acc"] == 0.0


def test_unlabeled_chart_values_use_reading_tolerance():
    """D-044: 값 표시 없는 차트의 값 자체는 5%, 계산값(차이·증감률)과 값 표시 있는 차트는 0.5%."""
    ch = {"type": "chart", "kind": "barh", "labels": False, "title": "신규임용", "corner": "연도",
          "cats": ["2016년", "2021년", "2025년"], "series": [["신규임용", [17095.0, 27769.0, 16243.0]]]}
    near = "<desc>2021년이 27,500으로 가장 크다.</desc>"            # 값 자체, 1% 차이
    diff = "<desc>2016년보다 2025년이 800 줄었다.</desc>"          # 계산값(차이 852), 6% 차이
    assert fact_score(near, [ch]) == (1, 1, 1)
    assert fact_score(near, [ch], strict=True) == (1, 1, 0)
    assert fact_score(diff, [ch]) == (1, 1, 0)
    lab = {**ch, "labels": True}
    assert fact_score(near, [lab]) == (1, 1, 0)
