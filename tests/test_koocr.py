"""KoOCR-Bench v2 하네스(D-014): 제출 텍스트 변환, AI Hub 출처 쪽 구분(D-025)."""
import json, stat, sys, time

import pytest

from hanparse_vl import koocr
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


def test_score_without_scorer_python_exits_with_setup_hint(tmp_path, monkeypatch):
    monkeypatch.setattr("sys.argv", ["koocr", "--root", str(tmp_path), "score", "--tag", "t",
                                     "--python", str(tmp_path / "nope" / "python")])
    with pytest.raises(SystemExit) as e:
        koocr.main()
    assert "koocr setup" in str(e.value)


def test_timeout_kills_whole_group(tmp_path):
    marker = tmp_path / "late"
    # 손자 프로세스(백그라운드)가 그룹째 끝나야 marker 를 만들지 못한다
    cmd = ["bash", "-c", f"(sleep 1.5; touch {marker}) & sleep 5"]
    with pytest.raises(SystemExit) as e:
        koocr._run_group(cmd, 0.3, "t")
    assert "timeout" in str(e.value).lower()
    time.sleep(2.0)
    assert not marker.exists()


def test_scorer_timeout_is_reported(tmp_path):
    (tmp_path / "score.sh").write_text("sleep 5\n")
    sub = tmp_path / "sub.jsonl"; sub.write_text("")
    with pytest.raises(SystemExit) as e:
        koocr._run_scorer("t", sub, tmp_path / "dump.jsonl", sys.executable, tmp_path, timeout=0.3)
    assert "timeout" in str(e.value).lower()


def _fake_python(root):
    py = root / ".venv" / "bin" / "python"
    py.parent.mkdir(parents=True)
    py.write_text("#!/bin/sh\nexit 0\n")
    py.chmod(py.stat().st_mode | stat.S_IEXEC)
    return py


def test_setup_is_noop_when_venv_ready(tmp_path, monkeypatch, capsys):
    _fake_python(tmp_path)
    calls = []
    monkeypatch.setattr(koocr.subprocess, "run", lambda cmd, **kw: calls.append(cmd) or koocr.subprocess.CompletedProcess(cmd, 0, "", ""))
    koocr.setup(tmp_path, "3.13", False)
    assert "ready" in capsys.readouterr().out
    assert len(calls) == 1 and calls[0][1] == "-c"  # 가져오기 검사만 했다


def test_setup_without_requirements_fails(tmp_path):
    with pytest.raises(SystemExit) as e:
        koocr.setup(tmp_path, "3.13", False)
    assert "requirements.txt" in str(e.value)


def test_setup_refuses_to_remove_non_venv_folder(tmp_path):
    (tmp_path / "requirements.txt").write_text("numpy\n")
    (tmp_path / ".venv").mkdir()
    (tmp_path / ".venv" / "keep.txt").write_text("x")
    with pytest.raises(SystemExit) as e:
        koocr.setup(tmp_path, "3.13", force=True)
    assert "pyvenv.cfg" in str(e.value)
    assert (tmp_path / ".venv" / "keep.txt").exists()
