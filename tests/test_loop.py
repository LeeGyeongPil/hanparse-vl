from hanparse_vl.loop import cut_char_loop, deloop, tail_char_loop, tail_loop


def test_in_line_cell_loop_is_cut():
    head = "관보\n\n<table>\n<tr><th rowspan=\"2\">구분</th>"
    t = head + "<th rowspan=\"2\"></th>" * 300 + "<th rows"
    hit = tail_char_loop(t)
    assert hit is not None
    out = cut_char_loop(t)
    assert out.startswith(head) and len(out) < len(head) + 60


def test_real_rows_and_leaders_are_kept():
    row = "<tr>" + "<td></td>" * 30 + "</tr>"            # 빈 칸 30개(270자): 실제 표에서 나올 수 있음
    dots = "목차 " + "·" * 200 + " 3"                    # 한 글자 점선은 조각 길이 4 미만
    nums = "<tr>" + "".join(f"<td>{i}</td>" for i in range(60)) + "</tr>"
    for t in (row, dots, nums, "본문\n" + row * 3):
        assert tail_char_loop(t) is None and cut_char_loop(t) == t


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
