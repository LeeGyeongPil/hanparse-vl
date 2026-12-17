"""행정안전부 보도자료(www.mois.go.kr)에서 같은 이름의 HWPX+PDF 첨부 짝을 내려받는다 (D-037).

  uv run python -m hanparse_vl.mois --target 1300 --out data/raw_mois [--max-pages 400]      새로 모으기
  uv run python -m hanparse_vl.mois --manifest data/manifest_mois.jsonl --out data/raw_mois   연구에 쓴 목록 그대로 받기
  uv run python -m hanparse_vl.mois --write-manifest data/manifest_mois.jsonl --out data/raw_mois  받은 폴더에서 목록 쓰기

- 정책브리핑(collect.py)과 따로 쓰는 또 하나의 보도자료 원천이다. 저장 형식은 collect.py 와 같다:
  <out>/<nttId>/doc.hwpx, doc.pdf, meta.json. 못 쓴 글은 <out>/_skipped.txt 에 이유와 남긴다.
- 목록: 보도자료 게시판(eGovFrame commonSelectBoardList.do) 쪽마다 글 번호(nttId). 본문(commonSelectBoardArticle.do)의
  첨부 링크(FileDown.do?atchFileId=..&fileSn=..) 글자가 파일명이다. 확장자만 다른 같은 이름의 .hwpx 와 .pdf 가 있어야 받는다.
- 라이선스: 본문 아래 "이 저작물은 … 공공누리 제N유형" 표기를 읽어 0·1유형만 받는다(2~4유형·표기 없음은 받지 않는다).
- 요청마다 1초 쉰다. 실패하면 5·20·60초 뒤 다시 시도하고, 한 글이 계속 실패해도 다음 글로 넘어간다.
"""
from __future__ import annotations

import argparse, html, http.client, json, re, time, urllib.request
from pathlib import Path

BASE = "https://www.mois.go.kr"
BBS = "BBSMSTR_000000000008"  # 보도자료
UA = {"User-Agent": "Mozilla/5.0 (hanparse-vl research data collection)"}
ALLOWED = {"kogl0", "kogl1"}


def get(url: str, tries: int = 4) -> bytes:
    for k in range(tries):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=60) as r:
                return r.read()
        except (OSError, http.client.HTTPException):
            if k == tries - 1:
                raise
            time.sleep((5, 20, 60)[min(k, 2)])
    raise RuntimeError("unreachable")


def article_url(nid: str) -> str:
    return f"{BASE}/frt/bbs/type010/commonSelectBoardArticle.do?bbsId={BBS}&nttId={nid}"


def list_ids(page: int) -> list[str]:
    s = get(f"{BASE}/frt/bbs/type010/commonSelectBoardList.do?bbsId={BBS}&pageIndex={page}").decode("utf-8", "replace")
    return list(dict.fromkeys(re.findall(rf"bbsId={BBS}&(?:amp;)?nttId=(\d+)", s)))


def text_of(s: str) -> str:
    return re.sub(r"\s+", " ", html.unescape(re.sub(r"<[^>]+>", " ", s))).strip()


def attachments(view: str) -> dict[str, tuple[str, str, str]]:
    """{확장자: (atchFileId, fileSn, 파일명)} — 다운로드 링크 안의 글자(뒤의 [ 크기 ] 는 뺌)가 파일명이다."""
    out = {}
    for m in re.finditer(r'FileDown\.do\?atchFileId=(\w+)&(?:amp;)?fileSn=(\d+)"[^>]*>(.*?)</a>', view, flags=re.S):
        name = re.sub(r"\s*\[\s*[\d.,]+\s*[KMG]?B\s*\]\s*$", "", text_of(m.group(3)))
        e = re.search(r"\.(hwpx|pdf)$", name, flags=re.I)
        if e:
            out.setdefault(e.group(1).lower(), (m.group(1), m.group(2), name))
    return out


def license_of(view: str) -> str:
    t = text_of(view)
    i = t.find("저작물은")
    m = re.search(r"공공누리\s*제?\s*([0-4])\s*유형", t[i: i + 300] if i >= 0 else "")
    return f"kogl{m.group(1)}" if m else "unknown"


def fetch_one(nid: str, out: Path) -> bool:
    time.sleep(1)
    url = article_url(nid)
    view = get(url).decode("utf-8", "replace")
    lic, att = license_of(view), attachments(view)
    stem = lambda n: n.rsplit(".", 1)[0]
    why = ("license:" + lic if lic not in ALLOWED
           else "no-pair" if not {"hwpx", "pdf"} <= att.keys() or stem(att["hwpx"][2]) != stem(att["pdf"][2])
           else None)
    if why:
        with open(out / "_skipped.txt", "a") as f:
            f.write(f"{nid}\t{why}\n")
        return False
    d = out / nid
    d.mkdir(parents=True, exist_ok=True)
    for ext in ("hwpx", "pdf"):
        fid, sn, _ = att[ext]
        time.sleep(1)
        (d / f"doc.{ext}").write_bytes(get(f"{BASE}/cmm/fms/FileDown.do?atchFileId={fid}&fileSn={sn}"))
    t = text_of(view)
    title = re.search(r"<title>([^<]+)</title>", view)
    date = re.search(r"등록일\s*:\s*(\d{4}\.\d{2}\.\d{2})", t)
    (d / "meta.json").write_text(json.dumps({
        "nttId": nid, "source": "행정안전부 보도자료(www.mois.go.kr)",
        "title": html.unescape(title.group(1).strip()) if title else None,
        "date": date.group(1) if date else None, "url": url,
        "file": att["hwpx"][2], "license": lic,
        "fetched": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
    }, ensure_ascii=False, indent=1))
    return True


def write_manifest(out: Path, path: Path, exclude: set[str]) -> None:
    rows = []
    for d in sorted(p for p in out.iterdir() if (p / "meta.json").exists() and p.name not in exclude):
        m = json.loads((d / "meta.json").read_text())
        rows.append({"id": m["nttId"], "url": m["url"], "license": f"KOGL Type {m['license'][-1]}",
                     "date": m.get("date"), "fetched": m.get("fetched")})
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
    print(f"manifest: {len(rows)} docs -> {path} (excluded {len(exclude)})")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--target", type=int, default=50)
    ap.add_argument("--out", default="data/raw_mois")
    ap.add_argument("--max-pages", type=int, default=400)
    ap.add_argument("--manifest", help="이 목록(jsonl, id 필드)의 글만 받는다")
    ap.add_argument("--write-manifest", help="받은 폴더에서 목록을 쓴다(받지 않음)")
    ap.add_argument("--exclude", help="목록에서 뺄 글 번호 파일(한 줄에 하나, 예: KoOCR 겹침 문서)")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    if a.write_manifest:
        ex = {l.strip() for l in open(a.exclude) if l.strip()} if a.exclude else set()
        return write_manifest(out, Path(a.write_manifest), ex)
    have = {p.name for p in out.iterdir() if (p / "meta.json").exists()}
    sk = out / "_skipped.txt"
    skipped = {l.split("\t")[0] for l in sk.read_text().splitlines()} if sk.exists() else set()
    if a.manifest:
        ids = [json.loads(l)["id"] for l in open(a.manifest) if l.strip()]
        for k, nid in enumerate(ids, 1):
            if nid in have:
                continue
            try:
                fetch_one(nid, out)
            except Exception as e:
                print(f"error {nid} {type(e).__name__}: {e}"[:200], flush=True)
            print(f"[{k}/{len(ids)}] {nid}", flush=True)
        return
    got, seen = len(have), 0
    for page in range(1, a.max_pages + 1):
        if got >= a.target:
            break
        time.sleep(1)
        for nid in list_ids(page):
            if got >= a.target:
                break
            if nid in have or nid in skipped:  # 새 글이 올라와 목록이 밀려도 같은 글을 다시 받지 않는다
                continue
            seen += 1
            try:
                ok = fetch_one(nid, out)
            except Exception as e:  # 한 글이 계속 실패해도 다음 글로 넘어간다
                print(f"error {nid} {type(e).__name__}: {e}"[:200], flush=True)
                skipped.add(nid)
                continue
            if ok:
                got += 1; have.add(nid)
                print(f"[{got}/{a.target}] p{page} {nid}", flush=True)
            else:
                skipped.add(nid)
    print(f"done: {got} pairs, {seen} views opened", flush=True)


if __name__ == "__main__":
    main()
