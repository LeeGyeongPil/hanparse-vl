"""정책브리핑 보도자료에서 같은 문서의 HWPX+PDF 첨부 쌍을 모은다.

사용: uv run python -m hanparse_vl.collect --target 50            # 최신 보도자료에서 새로 모으기
     uv run python -m hanparse_vl.collect --manifest data/manifest.jsonl  # 연구에 쓴 문서를 그대로 다시 받기
- 목록 쪽을 넘기며 보도자료를 열고, 첨부 중 같은 이름의 .hwpx 와 .pdf 가 모두 있는 것만 받는다.
- 요청 사이 1초 쉰다. 이미 받은 newsId 는 건너뛴다(이어하기).
- 각 폴더에 meta.json(newsId, 제목, 원문 주소, 라이선스 문구, 받은 시각)을 남긴다.
"""
import argparse, html, json, re, time, urllib.parse, urllib.request
from pathlib import Path

BASE = "https://www.korea.kr"
UA = {"User-Agent": "Mozilla/5.0 (research data collection; contact via GitHub)"}


def get(url: str) -> bytes:
    req = urllib.request.Request(url, headers=UA)
    with urllib.request.urlopen(req, timeout=60) as r:
        return r.read()


def list_ids(page: int) -> list[str]:
    s = get(f"{BASE}/briefing/pressReleaseList.do?pageIndex={page}").decode("utf-8", "replace")
    return list(dict.fromkeys(re.findall(r"pressReleaseView\.do\?newsId=(\d+)", s)))


def attachments(view: str) -> dict[str, tuple[str, str]]:
    """{확장자: (fileId, 파일명)} — 다운로드 링크 바로 앞의 파일명을 짝짓는다."""
    out = {}
    for m in re.finditer(r"download\.do\?fileId=(\d+)&amp;tblKey=(\w+)", view):
        seg = view[max(0, m.start() - 600): m.start()]
        names = re.findall(r'([^<>"/\\]{1,160}\.(hwpx|pdf))', seg, flags=re.I)
        if names:
            name, ext = names[-1]
            out.setdefault(ext.lower(), (m.group(1), m.group(2), html.unescape(name.strip())))
    return out


def fetch_one(nid: str, out: Path) -> bool:
    """보도자료 하나를 열어 같은 이름의 HWPX+PDF 가 있으면 내려받는다."""
    time.sleep(1)
    view = get(f"{BASE}/briefing/pressReleaseView.do?newsId={nid}").decode("utf-8", "replace")
    att = attachments(view)
    if not {"hwpx", "pdf"} <= att.keys():
        return False
    stem = lambda n: n.rsplit(".", 1)[0]
    if stem(att["hwpx"][2]) != stem(att["pdf"][2]):
        return False
    d = out / nid; d.mkdir(parents=True, exist_ok=True)
    for ext in ("hwpx", "pdf"):
        fid, tbl, _ = att[ext]
        time.sleep(1)
        (d / f"doc.{ext}").write_bytes(get(f"{BASE}/common/download.do?fileId={fid}&tblKey={tbl}"))
    title = re.search(r"<title>([^<]+)</title>", view)
    kogl = "공공누리 제1유형" in view and "텍스트에 한하여" in view
    (d / "meta.json").write_text(json.dumps({
        "newsId": nid, "title": html.unescape(title.group(1).strip()) if title else None,
        "url": f"{BASE}/briefing/pressReleaseView.do?newsId={nid}",
        "file": att["hwpx"][2], "kogl_type1_text_only": kogl,
        "fetched": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
    }, ensure_ascii=False, indent=1))
    return True


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", help="이 목록(jsonl, id 필드)의 문서만 다시 받는다")
    ap.add_argument("--target", type=int, default=50)
    ap.add_argument("--out", default="data/raw")
    ap.add_argument("--max-pages", type=int, default=30)
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    have = {p.name for p in out.iterdir() if (p / "meta.json").exists()}
    if a.manifest:
        ids = [json.loads(l)["id"] for l in open(a.manifest) if l.strip()]
        for nid in ids:
            if nid not in have:
                print(nid, "ok" if fetch_one(nid, out) else "missing", flush=True)
        return
    got, seen = len(have), 0
    for page in range(1, a.max_pages + 1):
        if got >= a.target:
            break
        for nid in list_ids(page):
            if got >= a.target:
                break
            if nid in have:
                continue
            seen += 1
            if not fetch_one(nid, out):
                continue
            got += 1
            print(f"[{got}/{a.target}] {nid}", flush=True)
    print(f"done: {got} pairs, {seen} views opened")


if __name__ == "__main__":
    main()
