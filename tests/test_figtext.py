"""그림 속 글자 가짜 정답(D-010): OCR 조각 줄 묶기, 그림 블록 채우기, 그림 글자 채점."""
import json

from hanparse_vl import bench
from hanparse_vl.figtext import fill_figures, group_lines


def test_group_lines_orders_rows_top_down_and_cells_left_right():
    # (글자, x, y, w, h) 원점 왼쪽 아래
    obs = [("프로그램", 0.4, 0.80, 0.3, 0.05), ("시간", 0.05, 0.81, 0.1, 0.05),
           ("등록", 0.4, 0.70, 0.2, 0.05), ("09:30", 0.05, 0.70, 0.2, 0.05)]
    assert group_lines(obs) == "시간 프로그램\n09:30 등록"


def test_group_lines_empty():
    assert group_lines([]) == ""


def test_fill_figures_in_order_and_idempotent():
    md = "제목\n\n<figure></figure>\n\n본문\n\n<figure></figure>"
    once = fill_figures(md, ["일정표", ""])
    assert once == "제목\n\n<figure>\n일정표\n</figure>\n\n본문\n\n<figure></figure>"
    assert fill_figures(once, ["일정표", ""]) == once


def _score(tmp_path, monkeypatch, pred: str) -> dict:
    monkeypatch.setattr(bench, "BL", tmp_path)
    page = {"id": "p1", "doc": "d", "page": 1, "image": "", "image_area": 0.3, "kind": "figure",
            "elements": [{"type": "para", "text": "붙임 일정표"},
                         {"type": "figure", "bbox": [0, 0, 1, 1], "text": "09:30 등록\n10:00 개회사 축사"}]}
    (tmp_path / "gt_dev.json").write_text(json.dumps([page], ensure_ascii=False))
    out = tmp_path / "pred" / "m"; out.mkdir(parents=True)
    (out / "p1.md").write_text(pred)
    bench.score("m", gset="dev")
    return json.loads((out / "_score_dev.json").read_text())["agg"]


def test_image_text_inside_figure_block_scores_full(tmp_path, monkeypatch):
    agg = _score(tmp_path, monkeypatch, "붙임 일정표\n\n<figure>\n09:30 등록\n10:00 개회사 축사\n</figure>")
    assert agg["text_1mCER"] == 1.0 and agg["fig_text_1mCER"] == 1.0 and agg["all_text_1mCER"] == 1.0


def test_image_text_outside_figure_block_counts_only_for_all_text(tmp_path, monkeypatch):
    agg = _score(tmp_path, monkeypatch, "붙임 일정표\n\n09:30 등록\n10:00 개회사 축사")
    assert agg["fig_text_1mCER"] == 0.0 and agg["all_text_1mCER"] == 1.0 and agg["text_1mCER"] < 0.5


def test_number_heavy_figure_text_is_treated_as_chart():
    from hanparse_vl.figtext import keep_text
    chart = "64.0 ('25)\n87.1 61.7 (23)\n76.9 72.4\n62.5 65.2 63.0 63.7 59.5\n대전 세종 대구"
    schedule = ("시간 프로그램\n09:30~10:00 등록 및 참석자 안내\n10:00~10:10 개회사 - 처장 (국가데이터처)\n"
                "10:10~10:15 축사 - 혁신관 (대전광역시)\n세션 1: 변화하는 범죄환경과 국제표준 대응")
    assert not keep_text(chart) and keep_text(schedule)


def test_xy_order_reads_columns_separately():
    from hanparse_vl.figtext import xy_order
    h = 0.04
    obs = [("공공기관", 0.05, 0.80, 0.25, h), ("민간기업", 0.40, 0.80, 0.2, h), ("전문가그룹", 0.72, 0.80, 0.25, h),
           ("한국데이터산업진흥원", 0.05, 0.70, 0.28, h), ("네이버", 0.40, 0.70, 0.1, h), ("동국대학교", 0.72, 0.70, 0.2, h),
           ("정보사회진흥원", 0.05, 0.60, 0.25, h), ("신한카드", 0.40, 0.60, 0.12, h)]
    assert xy_order(obs).split("\n") == ["공공기관", "한국데이터산업진흥원", "정보사회진흥원", "민간기업", "네이버",
                                         "신한카드", "전문가그룹", "동국대학교"]


def test_xy_order_keeps_words_on_one_line():
    from hanparse_vl.figtext import xy_order
    obs = [("모집기간", 0.05, 0.5, 0.15, 0.05), ("11.9(월)", 0.22, 0.5, 0.15, 0.05), ("다음 줄", 0.05, 0.4, 0.2, 0.05)]
    assert xy_order(obs) == "모집기간 11.9(월)\n다음 줄"


def test_legible_drops_tiny_text():
    from hanparse_vl.figtext import legible
    obs = [("큰 글", 0, 0.5, 0.3, 0.1, 0.9), ("깨알", 0, 0.1, 0.3, 0.02, 0.9)]
    assert [o[0] for o in legible(obs, fig_h_px=300)] == ["큰 글"]


def test_xy_order_keeps_label_value_rows():
    from hanparse_vl.figtext import xy_order
    h = 0.04
    obs = [("모집대상", 0.05, 0.8, 0.12, h), ("만 19세 ~ 만 39세 청년", 0.30, 0.8, 0.5, h),
           ("모집인원", 0.05, 0.7, 0.12, h), ("25명 내외", 0.30, 0.7, 0.2, h),
           ("신청방법", 0.05, 0.6, 0.12, h), ("청년인재 DB 에서 지원", 0.30, 0.6, 0.45, h)]
    assert xy_order(obs).split("\n") == ["모집대상 만 19세 ~ 만 39세 청년", "모집인원 25명 내외", "신청방법 청년인재 DB 에서 지원"]
