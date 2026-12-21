"""KDoc-OCRBench-V2 하네스(D-049): 표본 고르기, 쪽 그림, 채점 폴더, 결과 읽기."""
import json

import pytest

from hanparse_vl import kdoc


def _bench(tmp_path, pdfs):
    import pypdfium2 as pdfium
    root = tmp_path / "kdoc"
    (root / "pdfs").mkdir(parents=True)
    for name, cat in pdfs:
        doc = pdfium.PdfDocument.new()
        doc.new_page(595, 842)
        doc.save(str(root / "pdfs" / name))
        doc.close()
    (root / "categories.jsonl").write_text("".join(json.dumps({"pdf": n, "category": c, "raw": c}) + "\n" for n, c in pdfs))
    rows = {
        "text_present.jsonl": [{"pdf": n, "page": 1, "id": f"{n}_t", "type": "present", "text": "가나다"} for n, _ in pdfs],
        "tables.jsonl": [{"pdf": n, "page": 1, "id": f"{n}_c", "type": "table", "cell": "1"} for n, _ in pdfs],
        "header_footer_tests.jsonl": [{"pdf": pdfs[0][0], "page": 1, "id": "h", "type": "absent", "text": "1 / 9"}],
    }
    for f, rs in rows.items():
        (root / f).write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rs))
    return root


def test_pick_is_stable_and_per_category():
    pdfs = [f"d{i}.pdf" for i in range(10)]
    cats = {p: ("A" if i < 6 else "B") for i, p in enumerate(pdfs)}
    one = kdoc.pick(pdfs, cats, 2)
    assert one == kdoc.pick(list(reversed(pdfs)), cats, 2)
    assert sum(cats[p] == "A" for p in one) == 2 and sum(cats[p] == "B" for p in one) == 2
    assert kdoc.pick(pdfs, cats, 0) == pdfs


def test_render_caps_pixels(tmp_path):
    root = _bench(tmp_path, [("a.pdf", "A")])
    w, h = kdoc.render(root / "pdfs" / "a.pdf", tmp_path / "a.png", 200, 1_000_000)
    assert w * h <= 1_000_000 and h > w


def test_build_gt_writes_set(tmp_path, monkeypatch):
    root = _bench(tmp_path, [("a.pdf", "A"), ("b.pdf", "B")])
    monkeypatch.setattr(kdoc, "BL", tmp_path / "bench")
    monkeypatch.setattr("hanparse_vl.bench.BL", tmp_path / "bench")
    name = kdoc.build_gt(root, 0, 72, kdoc.MAX_PIXELS)
    gt = json.load(open(tmp_path / "bench" / f"gt_{name}.json"))
    assert name == "kdoc" and [g["id"] for g in gt] == ["a", "b"] and gt[1]["kind"] == "B"
    assert all((tmp_path / g["image"]).exists() for g in gt)


def test_score_dir_has_only_set_tests_and_clean_submissions(tmp_path):
    root = _bench(tmp_path, [("a.pdf", "A"), ("b.pdf", "B"), ("c.pdf", "A")])
    pdir = tmp_path / "pred"; pdir.mkdir()
    (pdir / "a.md").write_text("본문\n\n<table><tr><td>1</td></tr></table>\n\n<desc>가장 큰 값은 1</desc>\n<figure>\n그림 글자\n</figure>")
    (pdir / "b.md").write_text("b 본문")
    gt = [{"id": "a", "pdf": "a.pdf"}, {"id": "b", "pdf": "b.pdf"}]
    out = tmp_path / "score"
    n, missing = kdoc.build_score_dir(root, gt, pdir, out)
    assert (n, missing) == (2, [])
    assert sorted(p.name for p in out.glob("*.jsonl")) == sorted(kdoc.TEST_FILES)   # categories.jsonl 은 넣지 않는다
    pdfs_in_tests = {json.loads(l)["pdf"] for f in kdoc.TEST_FILES for l in open(out / f)}
    assert pdfs_in_tests == {"a.pdf", "b.pdf"} and sorted(p.name for p in (out / "pdfs").iterdir()) == ["a.pdf", "b.pdf"]
    sub = (out / kdoc.METHOD / "a_pg1_repeat1.md").read_text()
    assert "<desc>" not in sub and "가장 큰 값" not in sub and "<figure" not in sub and "그림 글자" in sub and "<table>" in sub
    # 빠진 예측은 알려 주고, 겹친 쪽은 뺀다
    n, missing = kdoc.build_score_dir(root, gt + [{"id": "c", "pdf": "c.pdf"}], pdir, out, drop={"b.pdf"})
    assert n == 1 and missing == ["c"] and not (out / kdoc.METHOD / "b_pg1_repeat1.md").exists()


def test_parse_result_reads_per_file_rates():
    text = """
============================================================
Final Summary with 95% Confidence Intervals:
hanparse             : Average Score: 70.5% ± 1.2% (average of per-JSONL scores)
    absent  : 80.0% average pass rate over 10 tests

    Results by JSONL file:
        baseline                      : 99.0% (99/100 tests)
        header_footer_tests.jsonl     : 80.0% (8/10 tests)
        tables.jsonl                  : 50.0% (50/100 tests)
        text_present.jsonl            : 53.0% (53/100 tests)
"""
    r = kdoc.parse_result(text)
    assert r["overall"] == 70.5 and r["ci_half"] == 1.2
    assert (r["baseline"], r["header_footer"], r["table"], r["long_text"]) == (99.0, 80.0, 50.0, 53.0)
    assert r["n_table"] == 100


def test_score_without_scorer_python_exits_with_setup_hint(tmp_path, monkeypatch):
    monkeypatch.setattr("sys.argv", ["kdoc", "--root", str(tmp_path), "score", "--tag", "t"])
    with pytest.raises(SystemExit) as e:
        kdoc.main()
    assert "kdoc setup" in str(e.value)


def test_overlap_reads_present_sentences(tmp_path):
    root = _bench(tmp_path, [("a.pdf", "A")])
    (root / "text_present.jsonl").write_text(json.dumps({"pdf": "a.pdf", "text": "짧음"}) + "\n"
                                             + json.dumps({"pdf": "a.pdf", "text": "이 문장은 열다섯 글자를 넘는 긴 문장입니다"}, ensure_ascii=False) + "\n")
    got = kdoc.present_texts(root, 15)
    assert list(got) == ["a.pdf"] and len(got["a.pdf"]) == 1
