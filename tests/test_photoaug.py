"""photoaug: 인쇄 쪽 → 사진 모양 변환 시험 (작은 가짜 데이터)."""
import json
from pathlib import Path

from PIL import Image

from hanparse_vl.photoaug import build


def _mk(root: Path, name: str, split_ids: dict) -> Path:
    d = root / name
    (d / "img").mkdir(parents=True, exist_ok=True)
    for split, ids in split_ids.items():
        with open(d / f"{split}.jsonl", "w") as f:
            for i, (rid, tgt) in enumerate(ids):
                Image.new("RGB", (200, 280), (250, 250, 250)).save(d / "img" / f"{rid}.png")
                f.write(json.dumps({"id": rid, "doc": f"doc_{rid}", "page": 1, "image": f"img/{rid}.png", "image_area": 0.3,
                                    "target_md": tgt, "elements": [{"type": "figure", "bbox": [0, 0, 1, 1]}]}) + "\n")
    (d / "test.jsonl").write_text(json.dumps({"id": "t1", "doc": "dt", "image": "img/x.png", "target_md": "시험", "elements": []}) + "\n")
    return d


def _run(tmp_path, out):
    a = _mk(tmp_path, "a", {"train": [("a1", "가나다"), ("a2", "라마바"), ("a3", "x" * 6000)], "val": [("a4", "사아자")]})
    b = _mk(tmp_path, "b", {"train": [("b1", "차카타")], "val": [("b2", "파하")]})
    return build([a, b], out, 3, 2)


def test_outputs_and_fields(tmp_path):
    st = _run(tmp_path, tmp_path / "o1")
    o = tmp_path / "o1"
    tr = [json.loads(l) for l in open(o / "train.jsonl")]
    va = [json.loads(l) for l in open(o / "val.jsonl")]
    assert (o / "stats.json").exists() and st["counts"]["train"]["total"] == 3
    ids = [r["id"] for r in tr + va]
    assert len(set(ids)) == len(ids) and all(i.startswith("pp_") for i in ids)
    assert all(r["id"] not in ("pp_a_t1",) for r in tr + va)  # test 미사용
    assert all((o / r["image"]).exists() and r["meta"]["photo"] for r in tr + va)
    assert all("x" * 10 not in r["target_md"] for r in tr)  # 긴 정답 제외
    assert {r["target_md"] for r in tr} <= {"가나다", "라마바", "차카타"}
    assert all(r["src_doc"].startswith("doc_") and "bbox" not in r["elements"][0] for r in tr)
    assert {r["id"] for r in va} == {"pp_a_a4", "pp_b_b2"}


def test_deterministic(tmp_path):
    _run(tmp_path, tmp_path / "o1")
    _run(tmp_path, tmp_path / "o2")
    a, b = tmp_path / "o1", tmp_path / "o2"
    assert (a / "train.jsonl").read_text() == (b / "train.jsonl").read_text()
    for p in (a / "img").iterdir():
        assert p.read_bytes() == (b / "img" / p.name).read_bytes()
