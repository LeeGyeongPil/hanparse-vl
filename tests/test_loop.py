from hanparse_vl.loop import deloop, tail_loop


def test_single_line_loop_is_cut():
    t = "제목\n본문 한 줄\n" + "보건복지부\n" * 30 + "보건"
    assert deloop(t) == "제목\n본문 한 줄\n보건복지부"


def test_block_loop_is_cut():
    blk = "행정복지센터 LPG 판매점\n추가 지원을 받으려면\n선불카드를 또"
    t = "앞 글\n" + "\n".join([blk] * 6) + "\n"
    assert deloop(t) == "앞 글\n" + blk


def test_short_repeats_are_kept():
    t = "1\n2\n투표해 주시기 바랍니다.\n(전자투표)\n투표해 주시기 바랍니다.\n(전자투표)\n끝"
    assert tail_loop(t) is None and deloop(t) == t
