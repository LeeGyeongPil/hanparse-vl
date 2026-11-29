"""KoOCR-Bench v2 하네스(D-014): 제출 텍스트 변환."""
from hanparse_vl.koocr import submission_text


def test_submission_drops_descriptions_and_unwraps_figures():
    md = "제목\n\n<table><tr><td>1</td></tr></table>\n\n<desc>설명 1</desc>\n\n<figure>\n포스터 글자\n</figure>"
    out = submission_text(md)
    assert "<desc>" not in out and "설명" not in out
    assert "<figure" not in out and "포스터 글자" in out and "<table>" in out
