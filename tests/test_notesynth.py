"""줄 친 노트 합성: 같은 씨앗은 같은 쪽, train/val 글 분리, 항목마다 한 문단, 정답 길이."""
import hashlib
import json
import random

import pytest

from hanparse_vl.examsynth import source_pool
from hanparse_vl.notesynth import CIRCLED, MAX_MD, make_page, note_fonts

WORDS = "정부 발표 지역 경제 성장 정책 시민 참여 환경 보호 교육 확대 지원 계획 추진 사업 효과 분석 결과 제도 개선".split()

pytestmark = pytest.mark.skipif(not note_fonts(), reason="글꼴 없음")


def _paras(tag: str, n: int = 40) -> list[str]:
    rng = random.Random(tag)
    return [" ".join(rng.choice(WORDS) + "을" for _ in range(rng.randint(8, 20))) + " " + tag + "입니다" for _ in range(n)]


@pytest.fixture(scope="module")
def pool(tmp_path_factory):
    d = tmp_path_factory.mktemp("ds")
    for split, tag in {"train": "훈련", "val": "검증", "test": "평가"}.items():
        with open(d / f"{split}.jsonl", "w") as f:
            for i, p in enumerate(_paras(tag)):
                f.write(json.dumps({"id": f"{split}{i}", "target_md": p}, ensure_ascii=False) + "\n")
    return d


def _mk(tmp, name):
    d = tmp / name
    d.mkdir()
    return d


def test_deterministic_and_split_isolated(pool, tmp_path):
    tr = source_pool([pool], "train")
    a = make_page("notes_train_00002", _mk(tmp_path, "a"), tr)
    b = make_page("notes_train_00002", _mk(tmp_path, "b"), tr)
    assert a and a["target_md"] == b["target_md"]
    assert hashlib.md5((tmp_path / "a/notes_train_00002.png").read_bytes()).digest() == \
        hashlib.md5((tmp_path / "b/notes_train_00002.png").read_bytes()).digest()
    assert "검증" not in a["target_md"] and "평가" not in a["target_md"]


def test_items_are_paragraphs_without_markup(pool, tmp_path):
    tr = source_pool([pool], "train")
    d = _mk(tmp_path, "c")
    for i in range(5):
        r = make_page(f"notes_train_{i:05d}", d, tr)
        md = r["target_md"]
        assert 0 < len(md) <= MAX_MD
        paras = md.split("\n\n")
        assert len(paras) >= 6
        assert all(p.strip() == p and "\n" not in p for p in paras)  # 줄 바꿈으로 나뉜 항목도 한 문단
        assert "<table" not in md and "<figure" not in md
        assert paras[0][0].isdigit()  # 첫 항목은 "N. 제목"
        assert any(p[0] in CIRCLED or p[0] in "•-→·(□" for p in paras[1:])
