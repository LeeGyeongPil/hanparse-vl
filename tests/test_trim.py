from hanparse_vl.bench import canon
from hanparse_vl.dataset import trim_to_page


def test_trims_text_from_previous_page():
    para = "◯의장 강창희 의사일정 제35항 농수산물 품질관리법 일부개정법률안, 의사일정 제36항 농어업 기본법 일부개정법률안을 상정합니다."
    page = canon("22 제324회 관리법 일부개정법률안, 의사일정 제36항 농어업 기본법 일부개정법률안을 상정합니다. 다음은")
    out = trim_to_page(para, page)
    assert out.startswith("관리법 일부개정법률안") and out.endswith("상정합니다.")


def test_keeps_small_symbol_differences():
    para = "○부의장 이병석 그러면 먼저 농수산물 품질관리법 일부개정법률안을 의결하도록 하겠습니다."
    page = canon("◯부의장 이병석 그러면 먼저 농수산물 품질관리법 일부개정법률안을 의결하도록 하겠습니다.")
    assert trim_to_page(para, page) == para


def test_trims_tail_that_continues_on_next_page():
    para = "투표 결과를 말씀드리겠습니다. 재석 197인 중 찬성 192인, 기권 5인으로서 농수산물 품질관리법 일부개정법률안은 가결되었음을 선포합니다."
    page = canon("앞 글 투표 결과를 말씀드리겠습니다. 재석 197인 중 찬성 192인, 기권 5인으로서")
    assert trim_to_page(para, page).endswith("5인으로서")
