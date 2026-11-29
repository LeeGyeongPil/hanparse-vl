"""정책브리핑 보도자료에서 같은 문서의 HWPX+PDF 첨부 쌍을 모은다.

사용: uv run python -m hanparse_vl.collect --target 50            # 최신 보도자료에서 새로 모으기
     uv run python -m hanparse_vl.collect --manifest data/manifest.jsonl  # 연구에 쓴 문서를 그대로 다시 받기
- 목록 쪽을 넘기며 보도자료를 열고, 첨부 중 같은 이름의 .hwpx 와 .pdf 가 모두 있는 것만 받는다.
- 요청 사이 1초 쉰다. 이미 받은 newsId 와 이미 열어 보고 뺀 newsId(<out>/_skipped.txt)는 건너뛴다(이어하기).
- --target 은 공공누리 0·1유형 문서 수 기준이다.
- 각 폴더에 meta.json(newsId, 제목, 원문 주소, 라이선스 문구, 받은 시각)을 남긴다.
"""
import argparse, html, http.client, json, re, time, urllib.parse, urllib.request
from pathlib import Path

BASE = "https://www.korea.kr"
UA = {"User-Agent": "Mozilla/5.0 (research data collection; contact via GitHub)"}


def get(url: str, tries: int = 4) -> bytes:
    """서버가 연결을 끊거나 오류를 내면 5·20·60초 쉬고 다시 시도한다."""
    for k in range(tries):
        try:
            req = urllib.request.Request(url, headers=UA)
            with urllib.request.urlopen(req, timeout=60) as r:
                return r.read()
        except (OSError, http.client.HTTPException):
            if k == tries - 1:
                raise
            time.sleep((5, 20, 60)[min(k, 2)])
    raise RuntimeError("unreachable")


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


ALLOWED = {"kogl0", "kogl1"}  # 텍스트 자유이용(0) · 출처표시(1)만 학습·평가에 쓴다. 2~4유형·미부착은 쓰지 않는다


def license_of(view: str) -> str:
    """보도자료 화면의 공공누리 표기를 kogl0~kogl4 / none / unknown 으로."""
    i = view.find("kogl_wrap")
    seg = re.sub(r"<[^>]+>", " ", view[i: i + 1500]) if i >= 0 else ""
    m = re.search(r"공공누리\s*제\s*([0-4])\s*유형", seg)
    if m:
        return f"kogl{m.group(1)}"
    return "none" if "공공누리가 부착되지 않은" in seg else "unknown"


def refresh_license(out: Path) -> None:
    """이미 받은 문서의 meta.json 에 license 를 다시 기록한다."""
    for d in sorted(p for p in out.iterdir() if (p / "meta.json").exists()):
        m = json.loads((d / "meta.json").read_text())
        if m.get("license"):
            continue
        time.sleep(1)
        m["license"] = license_of(get(m["url"]).decode("utf-8", "replace"))
        (d / "meta.json").write_text(json.dumps(m, ensure_ascii=False, indent=1))
        print(d.name, m["license"], flush=True)


def fetch_one(nid: str, out: Path) -> bool:
    """보도자료 하나를 열어 같은 이름의 HWPX+PDF 가 있으면 내려받는다. 못 쓰는 문서는 _skipped.txt 에 이유와 남긴다."""
    time.sleep(1)
    view = get(f"{BASE}/briefing/pressReleaseView.do?newsId={nid}").decode("utf-8", "replace")
    lic, att = license_of(view), attachments(view)
    stem = lambda n: n.rsplit(".", 1)[0]
    why = ("license:" + lic if lic not in ALLOWED  # 공공누리 0·1유형이 아니면 첨부를 받지 않는다
           else "no-pair" if not {"hwpx", "pdf"} <= att.keys() or stem(att["hwpx"][2]) != stem(att["pdf"][2])
           else None)
    if why:
        with open(out / "_skipped.txt", "a") as f:
            f.write(f"{nid}\t{why}\n")
        return False
    d = out / nid; d.mkdir(parents=True, exist_ok=True)
    for ext in ("hwpx", "pdf"):
        fid, tbl, _ = att[ext]
        time.sleep(1)
        (d / f"doc.{ext}").write_bytes(get(f"{BASE}/common/download.do?fileId={fid}&tblKey={tbl}"))
    title = re.search(r"<title>([^<]+)</title>", view)
    (d / "meta.json").write_text(json.dumps({
        "newsId": nid, "title": html.unescape(title.group(1).strip()) if title else None,
        "url": f"{BASE}/briefing/pressReleaseView.do?newsId={nid}",
        "file": att["hwpx"][2], "license": license_of(view),
        "fetched": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
    }, ensure_ascii=False, indent=1))
    return True


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", help="이 목록(jsonl, id 필드)의 문서만 다시 받는다")
    ap.add_argument("--refresh-license", action="store_true", help="받은 문서의 공공누리 유형을 다시 기록한다")
    ap.add_argument("--target", type=int, default=50)
    ap.add_argument("--out", default="data/raw")
    ap.add_argument("--max-pages", type=int, default=30)
    ap.add_argument("--exclude", default="data/koocr_exclude.txt",
                    help="받지 않을 문서 번호 목록(평가 전용 벤치마크의 원문서, koocr.py exclude 로 만든다)")
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    have = {p.name for p in out.iterdir() if (p / "meta.json").exists()}
    sk = out / "_skipped.txt"
    skipped = {l.split("\t")[0] for l in sk.read_text().splitlines()} if sk.exists() else set()
    ex = Path(a.exclude)
    skipped |= set(ex.read_text().split()) if ex.exists() else set()  # 벤치마크 원문서는 학습에 섞지 않는다
    if a.refresh_license:
        refresh_license(out); return
    if a.manifest:
        ids = [json.loads(l)["id"] for l in open(a.manifest) if l.strip()]
        for nid in ids:
            if nid not in have:
                print(nid, "ok" if fetch_one(nid, out) else "missing", flush=True)
        return
    got = sum(json.loads((out / n / "meta.json").read_text()).get("license") in ALLOWED for n in have)
    seen = 0
    for page in range(1, a.max_pages + 1):
        if got >= a.target:
            break
        for nid in list_ids(page):
            if got >= a.target:
                break
            if nid in have or nid in skipped:
                continue
            seen += 1
            if not fetch_one(nid, out):
                continue
            got += 1
            print(f"[{got}/{a.target}] {nid}", flush=True)
    print(f"done: {got} pairs, {seen} views opened")


if __name__ == "__main__":
    main()
