"""전자관보 표 쪽(D-027): 선으로 그린 표 PDF → 정답 HTML·줄 풀기·엄격한 관문·벤치마크 날짜 빼기·문서 단위 분할·분류 거르기.

네트워크 없이 PyMuPDF 로 작은 PDF 를 만들어 확인한다."""
import json
from datetime import date

import pytest

pymupdf = pytest.importorskip("pymupdf")
pdfplumber = pytest.importorskip("pdfplumber")

from hanparse_vl import gazette as gz

FS = 10.0  # 글자 크기(pt)


def _font():
    return pymupdf.Font("cjk")


def _page(doc):
    p = doc.new_page(width=595.2, height=841.92)
    p.insert_font(fontname="K", fontbuffer=_font().buffer)
    return p


def _text(p, x, y, s):
    p.insert_text((x, y), s, fontname="K", fontsize=FS)


def make_pdf(path, broken=False, diagonal=False):
    """제목·본문 두 줄(넘어간 줄) + 머리 2단(인구 colspan=2, 구분 rowspan=2) 표 + 쪽 번호.
    broken: 칸 경계를 가로지르는 낱말을 넣는다. diagonal: 칸 안에 사선 그림을 넣는다."""
    f = _font()
    doc = pymupdf.open()
    p = _page(doc)
    _text(p, 40, 60, "◉테스트청고시 제2026-1호")
    # 본문: 첫 줄이 오른쪽 끝(555)까지 차고 빈칸 글자로 끝난다 → 다음 줄과 띄어 이어진다
    words = "가나다 " * 60
    line1 = ""
    for w in words.split(" "):
        if f.text_length(line1 + w + " ", fontsize=FS) > 515:
            break
        line1 += w + " "
    _text(p, 40, 85, line1)
    _text(p, 40, 100, "라마바 고시합니다.")
    # 표: 열 경계(첫 열 너비 = '편입면' 너비 + 양쪽 여백 2pt → '적'은 다음 줄로 넘어간다)
    w0 = f.text_length("편입면", fontsize=FS) + 4
    X = [60, 60 + w0, 60 + w0 + 80, 60 + w0 + 160]
    Y = [140, 160, 180, 200, 220, 250]
    seg = []
    for y in (Y[0], Y[2], Y[3], Y[4], Y[5]):
        seg.append(((X[0], y), (X[3], y)))
    seg.append(((X[1], Y[1]), (X[3], Y[1])))          # 머리 1·2행 사이(구분 칸은 rowspan 이라 긋지 않는다)
    seg += [((X[0], Y[0]), (X[0], Y[5])), ((X[3], Y[0]), (X[3], Y[5])), ((X[1], Y[0]), (X[1], Y[5]))]
    seg.append(((X[2], Y[1]), (X[2], Y[5])))          # 남·여 사이(인구 칸은 colspan 이라 머리 1행에는 없다)
    for a, b in seg:
        p.draw_line(a, b, width=0.6)
    _text(p, X[0] + 2, Y[1] + 4, "구분")
    _text(p, X[1] + 30, Y[0] + 14, "인구")
    _text(p, X[1] + 30, Y[1] + 14, "남")
    _text(p, X[2] + 30, Y[1] + 14, "여")
    _text(p, X[0] + 2, Y[2] + 14, "서울")
    _text(p, X[1] + 30, Y[2] + 14, "1,234")
    _text(p, X[2] + 30, Y[2] + 14, "5,678")
    _text(p, X[0] + 2, Y[3] + 14, "부산")
    _text(p, X[1] + 30, Y[3] + 14, "2,345")
    _text(p, X[2] + 30, Y[3] + 14, "3,456")
    _text(p, X[0] + 2, Y[4] + 12, "편입면")              # 넘어간 칸 글자: '편입면\n적' → '편입면적'
    _text(p, X[0] + 2, Y[4] + 25, "적")
    if broken:
        _text(p, X[1] + 60, Y[4] + 18, "가로지르는긴낱말")  # 남·여 경계를 넘는다
    else:
        _text(p, X[1] + 30, Y[4] + 18, "1,000")
        _text(p, X[2] + 30, Y[4] + 18, "900")
    if diagonal:
        p.draw_line((X[2] + 5, Y[3] + 2), (X[3] - 5, Y[4] - 2), width=0.5)
    _text(p, 295, 830, "1")                               # 쪽 번호(정답에서 뺀다)
    doc.save(path)
    return path


def _record(path):
    mu, pl = pymupdf.open(path), pdfplumber.open(path)
    try:
        return gz.page_record(pl, mu, 0)
    finally:
        pl.close(); mu.close()


def test_table_html_unwrap_and_page_text(tmp_path):
    r, why, gate = _record(make_pdf(tmp_path / "ok.pdf"))
    assert why == "pass", (why, gate)
    md = r["target_md"]
    assert ("<table>\n"
            '<tr><th rowspan="2">구분</th><th colspan="2">인구</th></tr>\n'
            "<tr><th>남</th><th>여</th></tr>\n"
            "<tr><td>서울</td><td>1,234</td><td>5,678</td></tr>\n"
            "<tr><td>부산</td><td>2,345</td><td>3,456</td></tr>\n"
            "<tr><td>편입면적</td><td>1,000</td><td>900</td></tr>\n"
            "</table>") in md
    paras = md.split("\n\n")
    assert paras[0] == "◉테스트청고시 제2026-1호"
    assert paras[1].endswith("가나다 라마바 고시합니다.")      # 넘어간 본문 줄은 한 문단으로(빈칸으로 잇는다)
    assert "\n1\n" not in md and not md.rstrip().endswith("1")  # 쪽 번호는 빠진다
    assert all(gate[k] for k in ("count_agree", "shape_agree", "text_agree", "words_in_cells", "conserve"))
    assert r["n_tables"] == 1 and r["merged_tables"] == 1
    t = [e for e in r["elements"] if e["type"] == "table"][0]
    assert t["rows"] == 5 and t["cols"] == 3 and not t["layout"]


def test_gate_rejects_broken_table(tmp_path):
    r, why, _ = _record(make_pdf(tmp_path / "bad.pdf", broken=True))
    assert r is None and why in {"word_outside_cell", "text_mismatch", "shape_mismatch", "conservation"}
    r, why, _ = _record(make_pdf(tmp_path / "draw.pdf", diagonal=True))
    assert r is None and why == "drawing_in_cell"


def _line(text, x0, size=10.0, cw=10.0, gap_after=None):
    """가짜 줄: 글자마다 너비 cw(빈칸은 cw/4)."""
    chars, x = [], x0
    for ch in text:
        w = cw / 4 if ch == " " else cw
        chars.append({"text": ch, "x0": x, "x1": x + w, "top": 0.0, "bottom": size, "size": size})
        x += w
    return gz.Line(chars)


def test_unwrap_rule():
    right = 100.0
    # 낱말 가운데서 넘어감(끝 빈칸 없음, 남은 자리 < 다음 줄 첫 글자) → 붙여 잇는다
    assert gz.unwrap([_line("편입면적편입면적편", 5), _line("적", 5)], right) == ["편입면적편입면적편적"]
    # 빈칸 뒤에서 넘어감(다음 줄 첫 낱말이 남은 자리에 안 들어감) → 띄어 잇는다
    assert gz.unwrap([_line("가나다 라마바 ", 20), _line("사아자차 끝", 20)], right) == ["가나다 라마바 사아자차 끝"]
    # 다음 줄 첫 글자가 남은 자리에 들어갈 수 있었다 → 강제 줄바꿈(칸 안이면 <br>)
    assert gz.unwrap([_line("금융감독원", 20), _line("중소금융과", 20)], right) == ["금융감독원", "중소금융과"]
    # 영문 낱말이 낱말 경계에서 넘어감(끝 빈칸 글자 없음, 첫 글자는 들어가나 첫 낱말은 안 들어감) → 띄어 잇는다
    assert gz.unwrap([_line("가나다라마바사아", 5), _line("ABCDEFG 끝", 5)], right) == ["가나다라마바사아 ABCDEFG 끝"]
    # 글머리로 시작하는 줄은 강제 줄바꿈
    assert gz.unwrap([_line("가나다라마바사아자", 10), _line("나. 둘째", 10)], right) == ["가나다라마바사아자", "나. 둘째"]


def test_subscript_stays_in_line():
    """아래 첨자(CB₁)는 제 줄에 남고, 다음 줄과 섞이지 않는다."""
    ch = lambda t, x, top, size: {"text": t, "x0": x, "x1": x + size, "top": top, "bottom": top + size, "size": size}
    chars = [ch("C", 0, 0, 10), ch("B", 10, 0, 10), ch("1", 20, 4, 6), ch(" ", 26, 0, 2.5), ch("수", 28.5, 0, 10),
             ch("에", 0, 15, 10)]
    lines = gz.make_lines(chars)
    assert [l.text for l in lines] == ["CB1 수", "에"]


def test_benchmark_date_exclusion(tmp_path):
    m = tmp_path / "manifest.jsonl"
    rows = [{"id": "gwanbo_table/I0000000000000001734411316321000_p040", "slice": "gwanbo_table", "truth": "x"},
            {"id": "gwanbo_table/00000000000000001357017566838000_p023", "slice": "gwanbo_table"},
            {"id": "tables/00000000000000001600000000000000_p001", "slice": "tables"}]
    m.write_text("\n".join(json.dumps(r) for r in rows))
    assert gz.seq_date("I0000000000000001734411316321000") == date(2024, 12, 17)   # 13:55 KST
    days, seqs = gz.benchmark_exclusions(m)
    assert {date(2024, 12, 16), date(2024, 12, 17), date(2024, 12, 18), date(2013, 1, 1)} <= days
    assert date(2024, 12, 19) not in days and date(2020, 9, 13) not in days  # 다른 slice 는 보지 않는다
    assert seqs == {"I0000000000000001734411316321000", "00000000000000001357017566838000"}


def test_sample_dates_deterministic_weekdays():
    a, b = gz.sample_dates("2019-01", "2019-06", 3, 7), gz.sample_dates("2019-01", "2019-06", 3, 7)
    assert a == b and len(a) == 18 and all(d.weekday() < 5 for d in a)
    assert gz.parse_dates("20240102-20240107,20240110") == [date(2024, 1, d) for d in (2, 3, 4, 5, 10)]


def test_document_level_split():
    rows = [{"id": f"gz_{d}_p{p}", "doc": d, "page": p} for d in (f"D{i:03d}" for i in range(200)) for p in range(1, 6)]
    for r in rows:
        r["split"] = gz.split_of(r["doc"])
    by_doc = {}
    for r in rows:
        by_doc.setdefault(r["doc"], set()).add(r["split"])
    assert all(len(v) == 1 for v in by_doc.values())                 # 한 문서의 쪽은 한 분할에만
    n_val = sum(v == {"val"} for v in by_doc.values())
    assert 8 <= n_val <= 35
    chosen = gz.pick([r for r in rows if r["split"] == "train"], 50, 2)
    assert len(chosen) == 50 and max(sum(c["doc"] == d for c in chosen) for d in by_doc) <= 2


def test_category_deny_list():
    assert gz.deny_reason("인사", "국가공무원 임용") == "category:인사"
    assert gz.deny_reason("법원", "판결(수원지방법원)") == "category:법원"
    assert gz.deny_reason("고시", "법무부고시제2026-432호(국적회복)") == "title:국적"
    assert gz.deny_reason("공고", "국가보훈부공고제2026-302호(공시송달)") == "title:송달"
    assert gz.deny_reason("기타", "압수물환부공고 (대구지방공소청)") == "title:압수물"
    assert gz.deny_reason("공고", "인사혁신처공고(공직자 재산등록사항 공개)") == "title:재산"
    assert gz.deny_reason("고시", "영산강유역환경청고시(하천점용허가)") == "title:점용"
    assert gz.deny_reason("고시", "국가기술표준원고시제2026-0431호(한국산업표준 개정(2종))") is None
    assert gz.PERSONAL.search("소 유 자") and gz.PERSONAL.search("성명") and not gz.PERSONAL.search("소재지")


def test_personal_document_is_dropped(tmp_path):
    """앞쪽 표 머리에 '성명'·'소유자' 같은 열이 있으면 문서 전체(머리 없이 이어지는 쪽 포함)를 뺀다."""
    doc = pymupdf.open()
    for k in range(2):
        p = _page(doc)
        X, Y = [60, 160, 260], [100, 120, 140]
        for y in Y:
            p.draw_line((X[0], y), (X[2], y), width=0.6)
        for x in X:
            p.draw_line((x, Y[0]), (x, Y[2]), width=0.6)
        _text(p, 64, 114, "소유자" if k == 0 else "한***")
        _text(p, 164, 114, "지번" if k == 0 else "123")
        _text(p, 64, 134, "홍***")
        _text(p, 164, 134, "45-6")
    path = tmp_path / "p.pdf"
    doc.save(path)
    rows = gz.scan_doc((str(path), {"toc_seq": "X1"}, 10, 8))
    assert [r["result"] for r in rows] == ["personal_doc"]
