"""시험지 합성(D-0xx): 같은 씨앗은 같은 쪽, train/val 글 분리, 읽는 순서·선택지·금지어·정답 길이."""
import hashlib
import json
import random
import re

import pytest

from hanparse_vl.examsynth import CIRCLED, MAX_MD, exam_fonts, make_page, source_pool

WORDS = "정부 발표 지역 경제 성장 정책 시민 참여 환경 보호 교육 확대 지원 계획 추진 사업 효과 분석 결과 제도 개선".split()
FORBIDDEN = ["대학수학능력시험", "수능", "국어 영역", "평가원", "교육과정평가원", "제1교시"]

pytestmark = pytest.mark.skipif(not exam_fonts(), reason="글꼴 없음")


def _paras(tag: str, n: int = 40) -> list[str]:
    rng = random.Random(tag)
    return [" ".join(rng.choice(WORDS) + "을" for _ in range(rng.randint(8, 20))) + " " + tag + "입니다" for _ in range(n)]


def _fake_ds(root, split_tags: dict[str, str]):
    root.mkdir(parents=True, exist_ok=True)
    for split, tag in split_tags.items():
        with open(root / f"{split}.jsonl", "w") as f:
            for i, p in enumerate(_paras(tag)):
                f.write(json.dumps({"id": f"{split}{i}", "target_md": p}, ensure_ascii=False) + "\n")


@pytest.fixture(scope="module")
def pool(tmp_path_factory):
    d = tmp_path_factory.mktemp("ds")
    _fake_ds(d, {"train": "훈련", "val": "검증", "test": "평가"})
    return d


def test_pool_uses_only_requested_split(pool):
    tr, va = source_pool([pool], "train"), source_pool([pool], "val")
    assert tr and va
    assert all("훈련" in t for t in tr) and all("검증" in t for t in va)
    assert not any("평가" in t for t in tr + va)


def test_deterministic_and_isolated(pool, tmp_path):
    tr = source_pool([pool], "train")
    a = make_page("exam2_train_00003", _mk(tmp_path, "a"), tr)
    b = make_page("exam2_train_00003", _mk(tmp_path, "b"), tr)
    assert a["target_md"] == b["target_md"]
    assert hashlib.md5((tmp_path / "a/exam2_train_00003.png").read_bytes()).digest() == \
        hashlib.md5((tmp_path / "b/exam2_train_00003.png").read_bytes()).digest()
    assert "검증" not in a["target_md"] and "평가" not in a["target_md"]


def _mk(tmp, name):
    d = tmp / name
    d.mkdir()
    return d


def test_label_order_choices_and_limits(pool, tmp_path):
    tr = source_pool([pool], "train")
    d = _mk(tmp_path, "o")
    seen_full = seen_multi = 0
    for i in range(12):
        r = make_page(f"exam2_train_{i:05d}", d, tr)
        assert r is not None
        md = r["target_md"]
        assert 0 < len(md) <= MAX_MD
        nums = [int(m.group(1)) for m in re.finditer(r"^(\d+)\. ", md, re.M)]
        assert len(nums) >= 3 and nums == sorted(nums) and len(set(nums)) == len(nums)  # 왼쪽 단 문항이 오른쪽보다 앞
        # 문항마다 ①~⑤ 가 순서대로 한 줄씩
        assert len(re.findall(r"^①", md, re.M)) == len(nums)
        for q in re.findall(r"^①.*\n②.*\n③.*\n④.*\n⑤.*$", md, re.M):
            assert all(c in q for c in CIRCLED)
        assert not any(w in md for w in FORBIDDEN)
        assert not re.search(r"^(- ?\d+ ?-|\d+/\d+)$", md, re.M)  # 쪽 번호는 정답에 없다
        seen_full += r["meta"]["full_passage"]
        seen_multi += r["meta"]["multi_choice_lines"]


def test_no_forbidden_strings_in_fixed_text():
    from hanparse_vl import examsynth as e
    fixed = " ".join(e.TITLES + e.GROUP_HEAD + e.STEMS + e.STEMS_NOPASSAGE)
    assert not any(w in fixed for w in FORBIDDEN)
