"""손글씨 합성(D-016): 줄 나누기, 글꼴 글자 범위."""
from pathlib import Path

from PIL import ImageFont

from hanparse_vl.handwriting import covers, wrap

SANS = Path("/System/Library/Fonts/AppleSDGothicNeo.ttc")


def test_covers_ignores_spaces():
    cmap = {ord(c) for c in "가나다"}
    assert covers(cmap, "가 나") and not covers(cmap, "가 라")


def test_wrap_keeps_words_within_width():
    if not SANS.exists():  # macOS 글꼴이 없는 CI 에서는 건너뛴다
        return
    f = ImageFont.truetype(str(SANS), 30)
    lines = wrap("가나다 라마바 사아자 차카타 파하", f, 200, 1.0)
    assert len(lines) > 1 and all(sum(f.getlength(c) for c in l) <= 200 for l in lines)
    assert " ".join(lines) == "가나다 라마바 사아자 차카타 파하"
