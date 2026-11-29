"""여러 원본 형식(D-015): HWPX/HWP 구조 원본 고르기, 원본 폴더별 정렬 정밀도 파일."""
from pathlib import Path

from hanparse_vl.align import purity_path, source_of


def test_source_prefers_hwpx_then_hwp(tmp_path):
    (tmp_path / "doc.hwp").write_bytes(b"x")
    assert source_of(tmp_path).name == "doc.hwp"
    (tmp_path / "doc.hwpx").write_bytes(b"x")
    assert source_of(tmp_path).name == "doc.hwpx"


def test_purity_file_stays_inside_non_default_raw_folder():
    assert purity_path(Path("data/raw")) == Path("data/purity.json")
    assert purity_path(Path("data/raw_asm")) == Path("data/raw_asm/purity.json")
