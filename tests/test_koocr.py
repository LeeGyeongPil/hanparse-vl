"""KoOCR-Bench v2 하네스(D-014): 제출 텍스트 변환, AI Hub 출처 쪽 구분(D-025)."""
import json

from hanparse_vl.koocr import submission_text, third_party_ids


def test_submission_drops_descriptions_and_unwraps_figures():
    md = "제목\n\n<table><tr><td>1</td></tr></table>\n\n<desc>설명 1</desc>\n\n<figure>\n포스터 글자\n</figure>"
    out = submission_text(md)
    assert "<desc>" not in out and "설명" not in out
    assert "<figure" not in out and "포스터 글자" in out and "<table>" in out


def test_third_party_ids_picks_only_aihub_sources(tmp_path):
    rows = [{"id": "rwhw/ah81_1", "source": "aihub-81/realworld-1"},
            {"id": "rwhw/kyobo_1", "source": "kyobo-handwriting/realworld-2"},
            {"id": "tables/1", "source": "kogl"}, {"id": "x/2"}]
    (tmp_path / "manifest.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    assert third_party_ids(tmp_path) == {"rwhw/ah81_1"}
