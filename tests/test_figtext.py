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
