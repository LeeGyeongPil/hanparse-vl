"""그림 자리(D-006): 정답에 그림 블록을 어디 둘지, 채점에서 그림 블록을 빼는지."""
from hanparse_vl.bench import FIG, gt_text, plain
from hanparse_vl.dataset import place_figures

# PDF 좌표(아래가 0): [l, b, r, t]
TITLE = [50, 700, 550, 740]
BODY = [50, 400, 550, 500]
TABLE = [50, 100, 550, 380]


def test_figure_between_blocks_goes_before_next_lower_block():
    fig = [100, 520, 500, 690]  # 제목과 본문 사이
    assert place_figures([TITLE, BODY, TABLE], [fig]) == [1]


def test_figure_inside_block_goes_after_it():
    logo = [60, 705, 120, 735]  # 제목 상자 안 로고
    assert place_figures([TITLE, BODY, TABLE], [logo]) == [1]


def test_figure_below_everything_goes_last():
    assert place_figures([TITLE, BODY], [[100, 20, 500, 90]]) == [2]


def test_figure_blocks_are_removed_before_text_scoring():
    md = "제목\n\n<figure>막대 차트: 연도별 수출액</figure>\n\n본문"
    assert plain(FIG.sub("", md)) == "제목본문"
    assert plain(FIG.sub("", "본문\n\n<figure>끝나지 않은 설명")) == "본문"


def test_gt_text_skips_figures():
    pg = {"elements": [{"type": "para", "text": "가 나"}, {"type": "figure", "bbox": [0, 0, 1, 1]}]}
    assert gt_text(pg) == "가나"


def test_stacked_image_strips_merge_into_one_figure():
    from hanparse_vl.dataset import merge_tiles
    strips = [[50, 700 - 17 * k, 500, 717 - 17 * k] for k in range(18)]  # 포스터를 띠 18장으로
    assert merge_tiles(strips) == [[50, 700 - 17 * 17, 500, 717]]
    side = [[50, 100, 300, 400], [500, 100, 550, 400]]  # 떨어진 두 그림은 그대로
    assert merge_tiles(side) == side
