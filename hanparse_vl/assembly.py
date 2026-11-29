"""국회 회의록(제17~21대) HWP+PDF 수집: 2단 문서의 읽기 순서 학습·평가용 (D-015).

  uv run python -m hanparse_vl.assembly --per-term 4 [--terms 17 18 19 20 21] [--out data/raw_asm]

- 목록: 열린국회정보 본회의 회의록 API(인증키 없이 쪽당 5행). 행은 안건 단위라 회의 번호(CONFER_NUM)로 묶는다.
- 내려받기: record.assembly.go.kr 의 pdf.do / hwp.do (HWP 5.x). 요청 사이 1초 쉰다.
- 라이선스: 국회사무처가 저작재산권 전부를 가진 저작물은 공공누리 제1유형으로 개방(회의록 누리집 저작권 정책).
  meta.json 에 license=kogl1 과 출처를 남긴다.
- 단 수: PDF 본문 쪽에서 가운데 세로선을 가로지르는 글줄 비율로 2단 여부를 재어 meta.json 에 둔다(2단만 쓰려면
  dataset 단계에서 거른다).
- 출력: <out>/<회의 번호>/{doc.pdf, doc.hwp, meta.json}. 이미 받은 회의는 건너뛴다(이어하기).
"""
from __future__ import annotations

import argparse, json, time, urllib.parse, urllib.request
from pathlib import Path

API = "https://open.assembly.go.kr/portal/openapi/nzbyfwhwaoanttzje"
DL = "https://record.assembly.go.kr/assembly/viewer/minutes/download/{kind}.do?id={id}"
UA = {"User-Agent": "Mozilla/5.0 (research crawler; hanparse-vl)"}


def get(url: str, timeout: int = 60) -> bytes:
    with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=timeout) as r:
        return r.read()


TERM_YEARS = {17: range(2004, 2009), 18: range(2008, 2013), 19: range(2012, 2017), 20: range(2016, 2021),
              21: range(2020, 2025)}


def meetings(term: int, need: int) -> list[dict]:
    """한 대수의 본회의 회의를 need 개까지, 해마다 고르게(목록 API 는 CONF_DATE 가 필요하다).
    안건 행을 회의 번호로 묶는다."""
    years = list(TERM_YEARS[term])
    out: dict[int, dict] = {}
    for k, y in enumerate(years):
        want = need * (k + 1) // len(years)  # 해마다 몫만큼
        pi = 1
        while len(out) < want and pi <= 20:
            time.sleep(1)
            d = json.loads(get(API + "?" + urllib.parse.urlencode(
                {"Type": "json", "pSize": 5, "pIndex": pi, "DAE_NUM": term, "CONF_DATE": y})))
            key = next(iter(d))
            rows = d[key][1].get("row", []) if isinstance(d[key], list) and len(d[key]) > 1 else []
            if not rows:
                break
            for r in rows:
                if len(out) < want:
                    out.setdefault(r["CONFER_NUM"], {"id": str(r["CONFER_NUM"]), "title": r["TITLE"],
                                                     "date": r["CONF_DATE"], "term": term})
            pi += 1
    return list(out.values())


def column_ratio(pdf_path: Path, pages: int = 6) -> float:
    """본문 쪽(앞 2쪽 제외)에서 가운데 세로선을 가로지르는 글줄의 비율. 2단이면 0에 가깝다."""
    import pypdfium2 as pdfium

    pdf = pdfium.PdfDocument(str(pdf_path))
    try:
        cross = total = 0
        for p in range(2, min(len(pdf), 2 + pages)):
            page = pdf[p]
            W, _H = page.get_size()
            tp = page.get_textpage()
            for i in range(tp.count_rects()):
                l, _b, r, _t = tp.get_rect(i)
                if r - l > 20:
                    total += 1
                    cross += l < W / 2 - 5 and r > W / 2 + 5
            tp.close(); page.close()
        return round(cross / total, 3) if total else 1.0
    finally:
        pdf.close()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--terms", type=int, nargs="*", default=[17, 18, 19, 20, 21])
    ap.add_argument("--per-term", type=int, default=4)
    ap.add_argument("--out", default="data/raw_asm")
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    for term in a.terms:
        for m in meetings(term, a.per_term):
            d = out / m["id"]
            if (d / "meta.json").exists():
                continue
            d.mkdir(exist_ok=True)
            try:
                for kind in ("pdf", "hwp"):
                    time.sleep(1)
                    (d / f"doc.{kind}").write_bytes(get(DL.format(kind=kind, id=m["id"])))
                m.update({"license": "kogl1", "source": "국회 회의록(record.assembly.go.kr)",
                          "cross_ratio": column_ratio(d / "doc.pdf")})
            except Exception as e:  # 실패한 회의는 표시만 하고 넘어간다
                m["error"] = f"{type(e).__name__}: {e}"[:200]
            (d / "meta.json").write_text(json.dumps(m, ensure_ascii=False))
            print(m, flush=True)


if __name__ == "__main__":
    main()
