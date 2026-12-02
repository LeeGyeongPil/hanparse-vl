import json
import sys
from pathlib import Path

import pytest

from hanparse_vl import sft


def _make(ds: Path, prefix: str, n_train: int, n_val: int) -> None:
    ds.mkdir(parents=True)
    for split, n in (("train", n_train), ("val", n_val)):
        with open(ds / f"{split}.jsonl", "w") as f:
            for i in range(n):
                f.write(json.dumps({"id": f"{prefix}_{split}_{i}", "image": f"img/{prefix}_{i}.png",
                                    "target_md": f"{prefix} {i}"}, ensure_ascii=False) + "\n")


def _run(monkeypatch, *args: str) -> None:
    monkeypatch.setattr(sys, "argv", ["sft", *args])
    sft.main()


def _read(p: Path) -> list[dict]:
    return [json.loads(line) for line in open(p)]


def test_parse_source():
    assert sft.parse_source("data/tlong:2") == (Path("data/tlong"), 2)
    assert sft.parse_source("data/tlong") == (Path("data/tlong"), 1)
    with pytest.raises(ValueError):
        sft.parse_source("data/tlong:0")


def test_extra_repeat_train_only(tmp_path, monkeypatch):
    base, extra = tmp_path / "base", tmp_path / "extra"
    _make(base, "b", 5, 2)
    _make(extra, "x", 3, 2)
    _run(monkeypatch, "--ds", str(base), "--extra", f"{extra}:2", "--out", str(tmp_path / "out"))
    train = _read(tmp_path / "out" / "train.jsonl")
    valid = _read(tmp_path / "out" / "valid.jsonl")
    texts = [r["messages"][1]["content"] for r in train]
    assert len(train) == 5 + 3 * 2
    assert texts.count("x 0") == 2 and texts.count("b 0") == 1
    assert len(valid) == 2 + 2  # 검증 분할은 되풀이하지 않는다


def test_no_repeat_keeps_order(tmp_path, monkeypatch):
    base, extra = tmp_path / "base", tmp_path / "extra"
    _make(base, "b", 4, 1)
    _make(extra, "x", 3, 1)
    _run(monkeypatch, "--ds", str(base), "--extra", str(extra), "--out", str(tmp_path / "a"))
    _run(monkeypatch, "--ds", str(base), "--extra", f"{extra}:1", "--out", str(tmp_path / "b"))
    assert _read(tmp_path / "a" / "train.jsonl") == _read(tmp_path / "b" / "train.jsonl")
