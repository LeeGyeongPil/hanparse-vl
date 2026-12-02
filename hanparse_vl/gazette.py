"""전자관보(gwanbo.go.kr) 고시·공고의 표 쪽으로 학습 데이터를 만든다 (D-027).

  uv run --extra gazette python -m hanparse_vl.gazette crawl --dates sample --out ../../work/kodoc/raw_gz [--max-notices 2000]
  uv run --extra gazette python -m hanparse_vl.gazette build --raw ../../work/kodoc/raw_gz --out ../../work/kodoc/gz --train 1200 --val 60

- 왜: 공개 벤치마크에서 가장 약한 곳이 관보 표(gwanbo_table)와 넓은 통계표였다. 관보 고시·공고는 글자층과 선으로 그린
  표 테두리가 그대로 든 PDF 라, 표 구조·칸 글자를 사람 손 없이 정확히 뽑을 수 있다.
- 저작권: 관보는 저작권법 제7조의 보호받지 못하는 저작물(법령·고시·공고 등)이라 자유 이용(gwanbo.go.kr 저작권 정책).
- 수집(crawl): 날짜마다 게재 목록(SearchRestApi.jsp, mode=daily)을 받아 표가 있을 법한 분류만 남기고, 개인 정보가 많은
  분류·제목(DENY_*)은 받지 않는다. 고시·공고 하나씩 PDF 로 받는다(ofcttCntntDownload.do, cntnt_seq_no=목차 번호).
  요청은 초당 1회 이하, 이어하기(받은 파일·끝난 날짜는 다시 받지 않는다). 기록: <raw>/manifest.jsonl, dates.jsonl.
  * 날짜 표본(--dates sample): 2019-01~2026-11 달마다 평일 3일(고정 씨앗). 벤치마크 관보 쪽 id 에 든 시각(epoch ms)을
    한국 시각 날짜로 풀어 그 날짜 ±1일은 건너뛰고, 같은 번호(호·목차 번호)도 뺀다. 벤치마크 manifest 에서는 id·slice 만 읽는다.
- 만들기(build): 표가 있는 쪽마다 정답(target_md)을 읽는 순서대로 쓴다. 글 줄은 문단(빈 줄로 구분), 표는 HTML(첫 행 칸의
  가장 큰 rowspan 만큼 머리 행은 <th>, 병합 칸은 그려진 선에 맞춘 rowspan/colspan). 보도자료 정답(dataset.py)과 같은
  규칙이다: 레이아웃 상자(bench.is_layout)는 줄 글로, 숫자 데이터 표 뒤에는 <desc> 설명, 쪽 번호·관보 머리말은 뺀다.
  * 줄 풀기(unwrap): 칸·문단 안에서 자리가 모자라 넘어간 줄은 잇고(앞 줄 끝에 빈칸 글자가 있으면 띄어 잇고 없으면 붙인다,
    예: '편입면\\n적' → '편입면적'), 다음 줄 첫 글자(빈칸 뒤에서 넘어간 경우 첫 낱말)가 앞 줄 남은 자리에 들어갈 수 있었으면
    강제 줄바꿈으로 본다 — 칸 안은 <br>, 본문은 문단 나눔. 보도자료 정답에서 칸 안 <br> 이 한글 문서의 문단 나눔인 것과 같다.
  * 엄격한 관문(쪽 단위, 하나라도 어긋나면 쪽을 버린다): pdfplumber 와 PyMuPDF find_tables 의 표 개수·위치·행렬 모양·
    칸 글자(공백 무시)가 같아야 하고, 병합 칸이 격자를 빈틈·겹침 없이 덮어야 하며, 표 상자 안 낱말은 모두 정확히 한 칸 안에
    있어야 하고, 쪽 글자층(PyMuPDF, 머리말·쪽 번호 제외)과 정답 글자의 글자 수가 글자마다 같아야 한다. 이미지가 있는 쪽,
    표 칸 안(또는 밖)에 곡선·사선 그림이 있는 쪽(화학 구조식 등), 세로 글자, 개인 정보 열(PERSONAL)이 있는 쪽,
    정답이 5,500자를 넘는 쪽도 버린다.
  * 쪽 이미지: PyMuPDF 2배(144dpi) — A4 세로 1190×1684, 가로 1684×1190(보도자료 렌더와 같은 크기).
  * 분할은 문서(고시·공고) 해시로 한다(쪽 단위로 나누지 않는다). 쪽 고르기는 쪽 id 해시 순서로 문서를 돌아가며
    (--per-doc 상한) 고정으로 고른다.
- 출력: <out>/{train,val}.jsonl(sft.py --extra 형식, 쪽마다 meta), <out>/img/<id>.png, <out>/stats.json
- 개인 정보: 마스킹된 이름(예: 한***)은 인쇄된 그대로 둔다. 마스킹되지 않은 개인 정보는 더하지 않는다(분류·제목 거르기 +
  개인 정보 열 거르기 + 주민등록번호 꼴 거르기).
"""
from __future__ import annotations

import argparse, collections, hashlib, html, json, random, re, statistics, subprocess, sys, time, unicodedata
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

from .bench import canon, is_layout, plain
from .describe import describe_table

BASE = "https://gwanbo.go.kr"
UA = "hanparse-vl gazette table dataset builder (research; at most 1 request per second)"
KST = timezone(timedelta(hours=9))
MAX_CHARS = 5500

# ---------------- 분류·제목 거르기 ----------------
# 표가 있을 법하고 개인 정보가 적은 분류만 받는다. 인사·상훈·법원(판결·결정·형사보상)·헌법재판소·국가인권위원회(결정)·
# 광고 등은 사람 이름이 중심이라 받지 않는다.
ALLOW_CATEGORIES = {"고시", "공고", "지방자치단체", "기타", "대통령령", "총리령", "부령", "훈령"}
# 제목에 이 말이 들면 받지 않는다(보수적으로 넓게): 공직자 재산·병역 공개, 국적·귀화, 압수물 환부, 공시송달, 청문·처분·취소
# 같은 개인·업체 대상 행정 행위, 허가·등록·면허 명단, 토지 세목·보상(소유자 명단), 관인 등록(도장 그림), 징계·임용·포상 등.
DENY_TITLE = ("재산", "병역", "국적", "귀화", "압수물", "환부", "송달", "청문", "처분", "취소", "위반", "징계", "면직", "임용",
              "인사", "서훈", "포상", "표창", "훈장", "실종", "상속", "파산", "회생", "판결", "재결", "수용", "세목", "조서",
              "보상", "소유자", "점용", "광업권", "어업권", "면허", "자격취소", "자격정지", "자격상실", "합격", "명단", "허가",
              "등록", "관인", "공인", "직인", "인감", "사망", "입양", "학위", "선거인", "후보자", "당선", "정치자금", "회계보고",
              "선임", "해임", "임원", "말소", "폐업", "휴업", "신원", "개인", "주민")
# 쪽 안 표에 이런 열(머리 칸)이 있으면 개인 정보 명단으로 보고 버린다
PERSONAL = re.compile(r"성\s*명|소\s*유\s*자|생\s*년\s*월\s*일|주민\s*등록|대\s*표\s*자|관\s*계\s*인|점\s*용\s*자|신\s*청\s*인|"
                      r"권\s*리\s*자|채\s*무\s*자|상\s*속\s*인|피\s*의\s*자|수\s*령\s*인|명\s*의\s*인|^\s*이\s*름\s*$|^\s*성\s*함\s*$")
RRN = re.compile(r"\d{6}\s*-\s*[1-8]\d{6}")  # 주민등록번호 꼴(마스킹 안 된 것)


def deny_reason(category: str, title: str) -> str | None:
    """받지 않을 까닭(없으면 None). 분류가 허용 목록 밖이면 'category:<분류>', 제목에 금지어가 있으면 'title:<금지어>'."""
    if category not in ALLOW_CATEGORIES:
        return f"category:{category}"
    for w in DENY_TITLE:
        if w in title:
            return f"title:{w}"
    return None


# ---------------- 날짜 ----------------
def seq_date(seq: str) -> date | None:
    """관보 번호(예: I0000000000000001734411316321000)에 든 epoch ms(끝 3자리 앞 13자리)를 한국 시각 날짜로."""
    digits = re.sub(r"\D", "", seq)
    if len(digits) < 16:
        return None
    ms = int(digits[-16:-3])
    if not 10 ** 12 <= ms < 2 * 10 ** 12:
        return None
    return datetime.fromtimestamp(ms / 1000, tz=KST).date()


def benchmark_exclusions(manifest: Path) -> tuple[set[date], set[str]]:
    """벤치마크 관보 쪽(slice gwanbo_table)의 날짜 ±1일과 번호. manifest 에서는 id·slice 만 읽는다."""
    days, seqs = set(), set()
    if not manifest.exists():
        return days, seqs
    for line in open(manifest, encoding="utf-8"):
        r = json.loads(line)
        rid, sl = r.get("id", ""), r.get("slice", "")
        if "gwanbo" not in sl and not rid.startswith("gwanbo"):
            continue
        seq = rid.split("/")[-1].rsplit("_p", 1)[0]
        seqs.add(seq)
        d = seq_date(seq)
        if d:
            days.update(d + timedelta(days=k) for k in (-1, 0, 1))
    return days, seqs


def sample_dates(start: str = "2019-01", end: str = "2026-11", per_month: int = 3, seed: int = 0) -> list[date]:
    """달마다 평일 per_month 일(고정 씨앗). 돌려주는 순서도 씨앗으로 섞는다(중간에 멈춰도 해가 고르게 퍼지게)."""
    rng = random.Random(seed)
    y, m = map(int, start.split("-"))
    ey, em = map(int, end.split("-"))
    out = []
    while (y, m) <= (ey, em):
        d, days = date(y, m, 1), []
        while d.month == m:
            if d.weekday() < 5:
                days.append(d)
            d += timedelta(days=1)
        out += sorted(rng.sample(days, min(per_month, len(days))))
        y, m = (y + 1, 1) if m == 12 else (y, m + 1)
    rng.shuffle(out)
    return out


def parse_dates(spec: str) -> list[date]:
    """날짜 지정: 'sample[:시작달:끝달:달마다:씨앗]', 'YYYYMMDD', 'YYYYMMDD-YYYYMMDD'(평일 전부), 쉼표로 여럿."""
    out: list[date] = []
    for part in [p.strip() for p in spec.split(",") if p.strip()]:
        if part.startswith("sample"):
            a = part.split(":")[1:]
            out += sample_dates(a[0] if len(a) > 0 else "2019-01", a[1] if len(a) > 1 else "2026-11",
                                int(a[2]) if len(a) > 2 else 3, int(a[3]) if len(a) > 3 else 0)
        elif "-" in part:
            a, b = (datetime.strptime(x, "%Y%m%d").date() for x in part.split("-"))
            while a <= b:
                if a.weekday() < 5:
                    out.append(a)
                a += timedelta(days=1)
        else:
            out.append(datetime.strptime(part, "%Y%m%d").date())
    return out


# ---------------- 수집 ----------------
class Client:
    """gwanbo.go.kr 전용 HTTP. curl 로 보낸다(운영체제 인증서 저장소를 쓰므로 TLS 확인이 Python 저장소와 무관하다).
    쿠키는 cookie_jar 파일에 유지하고, 요청 사이 간격을 min_gap 초 이상 둔다."""

    def __init__(self, cookie_jar: Path | None = None, min_gap: float = 1.1):
        self.jar = str(cookie_jar) if cookie_jar else ""
        self.min_gap, self.last = min_gap, 0.0

    def post(self, path: str, data: dict, timeout: int = 120) -> bytes:
        wait = self.last + self.min_gap - time.monotonic()
        if wait > 0:
            time.sleep(wait)
        cmd = ["curl", "-sS", "--fail", "-m", str(timeout), "-A", UA, "-X", "POST"]
        if self.jar:
            cmd += ["-b", self.jar, "-c", self.jar]
        for k, v in data.items():
            cmd += ["--data-urlencode", f"{k}={v}"]
        try:
            r = subprocess.run(cmd + [BASE + path], capture_output=True, timeout=timeout + 10)
        finally:
            self.last = time.monotonic()
        if r.returncode:
            raise OSError(f"curl {r.returncode}: {r.stderr.decode(errors='replace').strip()[:200]}")
        return r.stdout


def daily_list(cl: Client, d: date) -> list[dict]:
    """그날 정호·별권에 실린 고시·공고 목록."""
    ds = d.strftime("%Y%m%d")
    raw = cl.post("/SearchRestApi.jsp", {"mode": "daily", "index": "gwanbo", "pQuery_tmp": "", "pageNo": "1",
                                         "listSize": "10000", "sort": "",
                                         "query": f"keyword_field_regdate:[{ds} TO {ds}] AND  keyword_category_order:(@@ORDER_NUM)"})
    data = json.loads(raw.decode("utf-8").strip()).get("data") or []
    out = []
    for c in data:
        for it in c.get("list") or []:
            url = it.get("stored_field_url", "")
            m = re.search(r"contentId=([A-Za-z0-9]+)", url)
            out.append({"date": ds, "category": c.get("category_name") or it.get("stored_category_name", ""),
                        "title": it.get("stored_field_subject", ""), "ebook_no": it.get("stored_ebook_no", ""),
                        "content_id": m.group(1) if m else "", "toc_seq": it.get("stored_toc_seq", ""),
                        "file_seq": it.get("stored_org_file_seq", ""), "issue": it.get("stored_field_keyword", "")})
    return out


def _jsonl(path: Path) -> list[dict]:
    return [json.loads(l) for l in open(path, encoding="utf-8")] if path.exists() else []


def crawl(dates: list[date], out: Path, max_notices: int, per_date: int, manifest: Path, seed: int = 0) -> dict:
    (out / "pdf").mkdir(parents=True, exist_ok=True)
    ex_days, ex_seqs = benchmark_exclusions(manifest)
    done_dates = {r["date"] for r in _jsonl(out / "dates.jsonl")}
    have = {r["toc_seq"]: r for r in _jsonl(out / "manifest.jsonl")}
    n_ok = sum(1 for r in have.values() if r.get("status") == "ok")
    cl = Client(out / "cookies.txt")
    list_errors = 0
    fd, fm = open(out / "dates.jsonl", "a"), open(out / "manifest.jsonl", "a")
    try:
        for d in dates:
            ds = d.strftime("%Y%m%d")
            if ds in done_dates:
                continue
            if n_ok >= max_notices:
                break
            if d in ex_days:
                fd.write(json.dumps({"date": ds, "status": "excluded_benchmark"}) + "\n"); fd.flush()
                continue
            try:
                items = daily_list(cl, d)
            except Exception as e:  # 목록 실패는 기록하지 않고 다음 날짜로(다시 돌리면 다시 시도). 5번 잇달아 실패하면 멈춘다
                print(f"{ds} list error: {e}", file=sys.stderr, flush=True)
                list_errors += 1
                if list_errors >= 5:
                    raise SystemExit("목록 요청이 5번 잇달아 실패해 멈춘다")
                continue
            list_errors = 0
            skipped: collections.Counter = collections.Counter()
            keep = []
            for it in items:
                why = deny_reason(it["category"], it["title"])
                if not why and {it["content_id"], it["toc_seq"], it["file_seq"]} & ex_seqs:
                    why = "benchmark_id"
                if why:
                    skipped[why] += 1
                else:
                    keep.append(it)
            random.Random(f"{seed}-{ds}").shuffle(keep)
            keep = keep[:per_date]
            got, complete = 0, True
            for it in keep:
                if n_ok >= max_notices:
                    complete = False
                    break
                if it["toc_seq"] in have or not it["toc_seq"]:
                    continue
                f = out / "pdf" / f"{ds}_{it['toc_seq']}.pdf"
                rec = {**it, "file": f"pdf/{f.name}"}
                try:
                    body = cl.post("/user/common/ofcttCntntDownload.do", {"cntnt_seq_no": it["toc_seq"]}, timeout=180)
                    if body[:4] != b"%PDF":
                        rec["status"] = "not_pdf"
                    else:
                        tmp = f.with_suffix(".part")
                        tmp.write_bytes(body); tmp.rename(f)
                        rec["status"], rec["bytes"] = "ok", len(body)
                        n_ok += 1; got += 1
                except Exception as e:
                    rec["status"] = f"error:{type(e).__name__}"
                if rec["status"].startswith("error"):
                    continue  # 내려받기 실패는 기록하지 않는다(다시 돌리면 다시 시도)
                have[it["toc_seq"]] = rec
                fm.write(json.dumps(rec, ensure_ascii=False) + "\n"); fm.flush()
            if complete:  # 상한에 걸려 중간에 멈춘 날짜는 끝난 것으로 적지 않는다
                fd.write(json.dumps({"date": ds, "status": "done" if items else "no_issue", "listed": len(items),
                                     "kept": len(keep), "downloaded": got, "skipped": dict(skipped)},
                                    ensure_ascii=False) + "\n"); fd.flush()
            print(f"{ds}: listed {len(items)} kept {len(keep)} got {got} (total {n_ok})", flush=True)
    finally:
        fd.close(); fm.close()
    return crawl_stats(out)


def crawl_stats(out: Path) -> dict:
    ds, ms = _jsonl(out / "dates.jsonl"), _jsonl(out / "manifest.jsonl")
    sk: collections.Counter = collections.Counter()
    for r in ds:
        sk.update(r.get("skipped", {}))
    return {"dates": collections.Counter(r["status"] for r in ds),
            "years": collections.Counter(r["date"][:4] for r in ds if r["status"] == "done"),
            "notices": collections.Counter(r["status"] for r in ms),
            "categories": collections.Counter(r["category"] for r in ms if r["status"] == "ok"),
            "skipped_by_category": {k: v for k, v in sk.items() if k.startswith("category")},
            "skipped_by_title": {k: v for k, v in sk.items() if k.startswith("title")},
            "skipped_benchmark_id": sk.get("benchmark_id", 0)}


# ---------------- 글자 줄 ----------------
@dataclass
class Line:
    chars: list = field(default_factory=list)  # pdfplumber 글자(dict), 왼쪽부터

    @property
    def ink(self) -> list:
        return [c for c in self.chars if c["text"].strip()]

    @property
    def x0(self) -> float:
        return self.ink[0]["x0"]

    @property
    def x1(self) -> float:
        return self.ink[-1]["x1"]

    @property
    def top(self) -> float:
        return min(c["top"] for c in self.ink)

    @property
    def bottom(self) -> float:
        return max(c["bottom"] for c in self.ink)

    @property
    def size(self) -> float:
        return statistics.median(c["size"] for c in self.ink)

    @property
    def trail_space(self) -> bool:
        return not self.chars[-1]["text"].strip()

    @property
    def text(self) -> str:
        """빈칸 글자는 그대로, 빈칸 글자 없이 벌어진 자리(글자 크기 0.3배 넘게)는 빈칸 하나로."""
        out, prev = [], None
        for c in self.chars:
            if prev is not None and c["text"].strip() and prev["text"].strip() and c["x0"] - prev["x1"] > 0.3 * c["size"]:
                out.append(" ")
            out.append(c["text"]); prev = c
        return "".join(out).strip()

    def first_word_width(self) -> float:
        """첫 낱말(첫 빈칸 앞까지)의 너비."""
        ink = self.ink
        end = ink[0]["x1"]
        for a, b in zip(ink, ink[1:]):
            if b["x0"] - a["x1"] > 0.3 * b["size"] or any(not c["text"].strip() and a["x1"] <= c["x0"] + 0.1 <= b["x0"]
                                                         for c in self.chars):
                break
            end = b["x1"]
        return end - ink[0]["x0"]


def make_lines(chars: list) -> list[Line]:
    """글자들을 줄로 묶는다. 글자 상자가 줄 첫 글자 상자와 세로로 절반 넘게 겹치면 같은 줄(아래·위 첨자도 같은 줄에
    들어가 제자리에 놓인다). 빈칸만 있는 줄은 버린다."""
    lines: list[Line] = []
    for c in sorted(chars, key=lambda c: (c["top"], c["x0"])):
        h = max(c["bottom"] - c["top"], 0.1)
        for ln in reversed(lines[-3:]):
            a = ln.chars[0]
            ov = min(a["bottom"], c["bottom"]) - max(a["top"], c["top"])
            if ov >= 0.5 * min(h, max(a["bottom"] - a["top"], 0.1)):
                ln.chars.append(c)
                break
        else:
            lines.append(Line([c]))
    out = []
    for ln in lines:
        ln.chars.sort(key=lambda c: c["x0"])
        while ln.chars and not ln.chars[0]["text"].strip():
            ln.chars.pop(0)
        if ln.ink:
            out.append(ln)
    return sorted(out, key=lambda l: (l.top, l.x0))


MARKER = re.compile(r"^(\d{1,3}[.)]|[가-하][.)]|\(\d{1,3}\)|\([가-하]\)|[①-⑳㉠-㉭㉮-㉻]|[○◦•·□■▢◉◎●※▶▷►-]|[IVX]+\.)")


LATIN = re.compile(r"[A-Za-z0-9]")


def wrap_joiner(prev: Line, nxt: Line, right: float) -> str | None:
    """줄 풀기 규칙. 자리가 모자라 넘어간 줄이면 잇는 글자(''·' '), 강제 줄바꿈이면 None.

    남은 자리 = right − 앞 줄 끝. 한글 문서는 한글을 글자 단위로, 영문·숫자를 낱말 단위로 넘긴다.
    - 앞 줄 끝에 빈칸 글자가 있으면: 다음 줄 첫 낱말이 남은 자리에 안 들어가면 띄어 잇는다.
    - 없으면: 다음 줄 첫 글자도 안 들어가면 낱말 가운데서 넘어간 것이라 붙여 잇고, 첫 글자가 영문·숫자이고 첫 글자는
      들어가나 첫 낱말이 안 들어가면 낱말 경계에서 넘어간 것이라 띄어 잇는다.
    - 그 밖(넉넉한 자리를 두고 바뀐 줄)과 다음 줄이 글머리(가. 1. ① ○ 등)로 시작하는 경우는 강제 줄바꿈."""
    if MARKER.match(nxt.text):
        return None
    gap = right - prev.x1
    slack = 0.15 * prev.size
    word = nxt.first_word_width()
    if prev.trail_space:
        return " " if gap < word + slack else None
    first = nxt.ink[0]
    if gap < (first["x1"] - first["x0"]) + slack:
        return ""
    if LATIN.match(first["text"]) and gap < word + slack:
        return " "
    return None


def unwrap(lines: list[Line], right: float) -> list[str]:
    """줄들을 강제 줄바꿈 단위 조각으로 잇는다."""
    parts: list[str] = []
    for i, ln in enumerate(lines):
        j = wrap_joiner(lines[i - 1], ln, right) if i else None
        if j is None:
            parts.append(ln.text)
        else:
            parts[-1] = parts[-1].rstrip() + j + ln.text
    return parts


# ---------------- 표 격자 ----------------
def grid_spans(cells: list) -> tuple[list[dict], int, int]:
    """pdfplumber 칸 상자들을 선 좌표 격자에 맞춰 (행, 열, rowspan, colspan, 상자) 로. 2pt 안의 좌표는 한 선으로 본다."""
    def merge(v):
        out: list[float] = []
        for a in sorted(v):
            if not out or a - out[-1] >= 2:
                out.append(a)
        return out
    xs = merge({round(c[0], 1) for c in cells} | {round(c[2], 1) for c in cells})
    ys = merge({round(c[1], 1) for c in cells} | {round(c[3], 1) for c in cells})
    idx = lambda v, a: min(range(len(v)), key=lambda i: abs(v[i] - a))
    spans = []
    for c in cells:
        c0, c1, r0, r1 = idx(xs, c[0]), idx(xs, c[2]), idx(ys, c[1]), idx(ys, c[3])
        spans.append({"r": r0, "c": c0, "rs": r1 - r0, "cs": c1 - c0, "bbox": tuple(c)})
    return spans, len(ys) - 1, len(xs) - 1


def tiles(spans: list[dict], nr: int, nc: int) -> bool:
    """병합 칸들이 격자를 빈틈·겹침 없이 덮는가."""
    occ: collections.Counter = collections.Counter()
    for s in spans:
        if s["rs"] < 1 or s["cs"] < 1:
            return False
        for i in range(s["r"], s["r"] + s["rs"]):
            for j in range(s["c"], s["c"] + s["cs"]):
                occ[(i, j)] += 1
    return len(occ) == nr * nc and all(v == 1 for v in occ.values())


def header_rows(spans: list[dict]) -> int:
    """머리 행 수 = 첫 행 칸들의 가장 큰 rowspan (hwpdown to_html 과 같은 규칙)."""
    first = [s["rs"] for s in spans if s["r"] == 0]
    return max(first) if first else 1


def table_html(spans: list[dict], nr: int) -> str:
    """보도자료 정답과 같은 HTML 표: 머리 행 <th>, 행마다 줄바꿈, 칸 글자는 escape, 칸 안 강제 줄바꿈은 <br>."""
    hdr = header_rows(spans)
    out = ["<table>"]
    for r in range(nr):
        tag = "th" if r < hdr else "td"
        row = sorted((s for s in spans if s["r"] == r), key=lambda s: s["c"])
        out.append("<tr>" + "".join(
            f"<{tag}" + (f' rowspan="{s["rs"]}"' if s["rs"] > 1 else "") + (f' colspan="{s["cs"]}"' if s["cs"] > 1 else "")
            + ">" + "<br>".join(html.escape(p, quote=False) for p in s["parts"]) + f"</{tag}>" for s in row) + "</tr>")
    out.append("</table>")
    return "\n".join(out)


def _inside(c: dict, b, tol: float = 0.0) -> bool:
    cx, cy = (c["x0"] + c["x1"]) / 2, (c["top"] + c["bottom"]) / 2
    return b[0] - tol <= cx <= b[2] + tol and b[1] - tol <= cy <= b[3] + tol


PAD_MAX = 6.0  # 칸 안쪽 여백 추정 상한(pt). 가운데 정렬 칸은 왼쪽 여백을 알 수 없어 이 값을 쓴다


def cell_parts(chars: list, b) -> list[str]:
    """칸 글자들 → 강제 줄바꿈 조각. 오른쪽 한계 = 칸 오른쪽 − 안쪽 여백(왼쪽 여백 추정, 상한 PAD_MAX)."""
    lines = make_lines(chars)
    if not lines:
        return []
    pad = min(max(min(l.x0 for l in lines) - b[0], 0.5), PAD_MAX)
    return [p for p in unwrap(lines, b[2] - pad) if p]


# ---------------- 쪽 ----------------
HEAD_FOOT = re.compile(r"^(관\s*보\s*제?\s*[\d,]+\s*호.*|[\d\s\-–—]+|.*\d{4}\s*\.\s*\d{1,2}\s*\.\s*\d{1,2}\s*\.?\s*\([월화수목금토일]요일\).*)$")
BAND = 0.05  # 쪽 위·아래 이 비율 안의 머리말·쪽 번호 줄은 정답에서 뺀다


def _norm_txt(s: str) -> str:
    return unicodedata.normalize("NFC", s)


def _bad_drawing(item) -> bool:
    """표 선·칸 바탕이 아닌 그림 획(곡선·사선)인가."""
    kind = item[0]
    if kind == "c":
        return True
    if kind == "l":
        p, q = item[1], item[2]
        return abs(p.x - q.x) > 1 and abs(p.y - q.y) > 1
    if kind == "qu":
        q = item[1]
        return not q.is_rectangular
    return False


def page_record(pdf_pl, pdf_mu, pno: int) -> tuple[dict | None, str, dict]:
    """한 쪽 → (정답 기록 또는 None, 결과('pass'·'no_table'·실패 까닭), 관문 결과)."""
    pp, mp = pdf_pl.pages[pno], pdf_mu[pno]
    gate: dict = {}
    if mp.rotation:
        return None, "rotated", gate
    pt = sorted(pp.find_tables(), key=lambda t: (t.bbox[1], t.bbox[0]))
    ft = sorted(mp.find_tables().tables, key=lambda t: (t.bbox[1], t.bbox[0]))
    if not pt and not ft:
        return None, "no_table", gate
    gate["count_agree"] = len(pt) == len(ft)
    if not gate["count_agree"]:
        return None, "count_mismatch", gate
    W, H = float(pp.width), float(pp.height)
    if mp.get_image_info():
        return None, "raster_image", gate
    tb = [t.bbox for t in pt]
    for path in mp.get_drawings():
        if any(_bad_drawing(it) for it in path["items"]):
            r = path["rect"]
            inside = any(r.x0 < b[2] and r.x1 > b[0] and r.y0 < b[3] and r.y1 > b[1] for b in tb)
            return None, "drawing_in_cell" if inside else "drawing_outside_table", gate
    chars = [c for c in pp.dedupe_chars().chars]
    for c in chars:
        c["text"] = _norm_txt(c["text"])
    if any(not c.get("upright", True) for c in chars if c["text"].strip()):
        return None, "vertical_text", gate
    tables = []
    for k, (t, f) in enumerate(zip(pt, ft)):
        if max(abs(a - b) for a, b in zip(t.bbox, f.bbox)) > 3:
            gate["bbox_agree"] = False
            return None, "bbox_mismatch", gate
        spans, nr, nc = grid_spans(t.cells)
        if not tiles(spans, nr, nc):
            gate["tiling"] = False
            return None, "tiling", gate
        a = [[re.sub(r"\s+", "", x or "") for x in row] for row in t.extract()]
        bm = [[re.sub(r"\s+", "", x or "") for x in row] for row in f.extract()]
        if not (f.row_count == len(a) == nr and f.col_count == nc and all(len(r) == nc for r in a)):
            gate["shape_agree"] = False
            return None, "shape_mismatch", gate
        if [[_norm_txt(x) for x in r] for r in a] != [[_norm_txt(x) for x in r] for r in bm]:
            gate["text_agree"] = False
            return None, "text_mismatch", gate
        # 표 상자 안 낱말은 모두 정확히 한 칸 안에
        for w in pp.within_bbox(t.bbox, strict=False).extract_words():
            host = [s for s in spans if _inside(w, s["bbox"], 1)]
            if len(host) != 1 or w["x0"] < host[0]["bbox"][0] - 1.5 or w["x1"] > host[0]["bbox"][2] + 1.5:
                gate["words_in_cells"] = False
                return None, "word_outside_cell", gate
        for s in spans:
            s["parts"] = cell_parts([c for c in chars if _inside(c, s["bbox"])], s["bbox"])
        tables.append({"bbox": t.bbox, "spans": spans, "rows": nr, "cols": nc})
    gate.update({"bbox_agree": True, "tiling": True, "shape_agree": True, "text_agree": True, "words_in_cells": True})
    # 표 밖 글 줄 → 머리말·쪽 번호 빼기 → 문단
    rest = [c for c in chars if not any(_inside(c, t["bbox"], 1) for t in tables)]
    lines, dropped = [], []
    for ln in make_lines(rest):
        if (ln.bottom < H * BAND or ln.top > H * (1 - BAND)) and HEAD_FOOT.match(ln.text):
            dropped.append(ln)
        else:
            lines.append(ln)
    right = max([l.x1 for l in lines] + [W * 0.9])
    items = [(l.top, "line", l) for l in lines] + [(t["bbox"][1], "table", t) for t in tables]
    items.sort(key=lambda x: (x[0], x[1] == "line"))
    blocks: list[tuple[str, dict, str]] = []  # (종류, 채점 요소, 정답 조각)
    run: list[Line] = []

    def flush():
        for p in unwrap(run, right):
            if p:
                blocks.append(("para", {"type": "para", "text": p}, p))
        run.clear()
    n_data, merged = 0, 0
    personal = False
    for _, kind, x in items:
        if kind == "line":
            run.append(x); continue
        flush()
        cells = [{"r": s["r"], "c": s["c"], "rs": s["rs"], "cs": s["cs"], "text": re.sub(r"\s+", "", "".join(s["parts"]))}
                 for s in sorted(x["spans"], key=lambda s: (s["r"], s["c"]))]
        el = {"type": "table", "rows": x["rows"], "cols": x["cols"], "cells": cells}
        el["layout"] = is_layout(el)
        if not any(c["text"] for c in cells):
            return None, "empty_table", gate
        hdr = header_rows(x["spans"])
        if any(PERSONAL.search(" ".join(s["parts"])) for s in x["spans"] if s["r"] < hdr + 1):
            personal = True
        if el["layout"]:
            rows: dict[int, list[str]] = {}
            for s in sorted(x["spans"], key=lambda s: (s["r"], s["c"])):
                t = " ".join(" ".join(s["parts"]).split())
                if t:
                    rows.setdefault(s["r"], []).append(t)
            md = "\n".join(" ".join(v) for _, v in sorted(rows.items()))
        else:
            md = table_html(x["spans"], x["rows"])
            n_data += 1
            merged += any(s["rs"] > 1 or s["cs"] > 1 for s in x["spans"])
            desc = describe_table(el)
            if desc:
                el["desc"] = desc; md = f"{md}\n\n<desc>{desc}</desc>"
        blocks.append(("table", el, md))
    flush()
    if personal:
        return None, "personal_columns", gate
    if not n_data:
        return None, "no_data_table", gate
    target = "\n\n".join(m for _, _, m in blocks if m)
    if RRN.search(target):
        return None, "rrn_pattern", gate
    # 글자 보존: 쪽 글자층(PyMuPDF, 뺀 머리말 줄 제외) ↔ 정답 글자(설명 제외)
    ref = []
    for b in mp.get_text("dict")["blocks"]:
        for l in b.get("lines", []):
            x0, y0, x1, y1 = l["bbox"]
            if any(d.x0 - 1 <= (x0 + x1) / 2 <= d.x1 + 1 and d.top - 2 <= (y0 + y1) / 2 <= d.bottom + 2 for d in dropped):
                continue
            ref.append("".join(s["text"] for s in l["spans"]))
    body = re.sub(r"<desc>.*?</desc>", "", target, flags=re.S)
    gate["conserve"] = collections.Counter(canon(_norm_txt("".join(ref)))) == collections.Counter(plain(body))
    if not gate["conserve"]:
        return None, "conservation", gate
    if len(target) > MAX_CHARS:
        return None, "too_long", gate
    return {"target_md": target, "elements": [e for _, e, _ in blocks], "n_tables": n_data, "merged_tables": merged,
            "landscape": W > H}, "pass", gate


VAL_MOD = 10  # 문서 해시 % 10 == 0 → val (약 10%)


def split_of(doc: str) -> str:
    return "val" if int(hashlib.sha1(doc.encode()).hexdigest(), 16) % VAL_MOD == 0 else "train"


def scan_doc(args: tuple) -> list[dict]:
    """문서 하나의 쪽들을 관문에 통과시킨다(다중 처리 일꾼). 쪽 순서는 문서 번호 씨앗으로 섞고 scan 쪽까지만 본다."""
    import warnings
    warnings.filterwarnings("ignore")
    import pdfplumber, pymupdf
    path, rec, scan, keep = args
    out = []
    try:
        mu = pymupdf.open(path)
        pl = pdfplumber.open(path)
    except Exception as e:
        return [{"doc": rec["toc_seq"], "page": 0, "result": f"open_error:{type(e).__name__}"}]
    try:
        if personal_doc(pl):  # 앞 3쪽 표 머리에 개인 정보 열이 있으면 문서 전체를 뺀다(머리 없이 이어지는 쪽까지)
            return [{"doc": rec["toc_seq"], "page": 0, "result": "personal_doc"}]
        order = list(range(len(mu)))
        random.Random(rec["toc_seq"]).shuffle(order)
        passed = 0
        for pno in order[:scan]:
            try:
                r, why, gate = page_record(pl, mu, pno)
            except Exception as e:
                r, why, gate = None, f"error:{type(e).__name__}", {}
            row = {"doc": rec["toc_seq"], "page": pno + 1, "result": why, "gate": gate}
            if r:
                row.update(r); passed += 1
            out.append(row)
            pl.pages[pno].close()  # 쪽 캐시를 비운다(큰 문서에서 메모리가 쌓이지 않게)
            if passed >= keep:
                break
    finally:
        pl.close(); mu.close()
    if any(r["result"] == "personal_columns" for r in out):  # 어느 쪽에서든 개인 정보 열이 나오면 문서 전체를 뺀다
        for r in out:
            if r["result"] == "pass":
                for k in ("target_md", "elements", "n_tables", "merged_tables", "landscape"):
                    r.pop(k, None)
                r["result"] = "personal_doc"
    return out


def personal_doc(pl, pages: int = 3) -> bool:
    """문서 앞 pages 쪽의 표 첫 3행에 개인 정보 열(PERSONAL)이 있는가."""
    for pg in pl.pages[:pages]:
        try:
            for t in pg.find_tables():
                if any(x and PERSONAL.search(x) for row in t.extract()[:3] for x in row):
                    return True
        finally:
            pg.close()
    return False


def pick(rows: list[dict], n: int, per_doc: int) -> list[dict]:
    """쪽 id 해시 순서로 문서를 돌아가며 n 쪽(문서당 per_doc 상한)."""
    rows = sorted(rows, key=lambda r: hashlib.sha1(r["id"].encode()).hexdigest())
    by_doc: dict[str, list] = {}
    for r in rows:
        by_doc.setdefault(r["doc"], []).append(r)
    queues = [q[:per_doc] for q in by_doc.values()]
    out = []
    while len(out) < n and any(queues):
        for q in queues:
            if q and len(out) < n:
                out.append(q.pop(0))
    return out


def build(raw: Path, out: Path, n_train: int, n_val: int, per_doc: int, scan: int, workers: int) -> dict:
    import multiprocessing as mp
    import pymupdf
    man = [r for r in _jsonl(raw / "manifest.jsonl") if r.get("status") == "ok"]
    jobs = [(str(raw / r["file"]), r, scan, per_doc) for r in man]
    info = {r["toc_seq"]: r for r in man}
    results: list[dict] = []
    with mp.get_context("spawn").Pool(workers) as pool:
        for i, rows in enumerate(pool.imap_unordered(scan_doc, jobs, chunksize=1)):
            results += rows
            if (i + 1) % 100 == 0:
                print(f"scanned {i + 1}/{len(jobs)} docs, pages passed {sum(r['result'] == 'pass' for r in results)}",
                      flush=True)
    passed = []
    for r in results:
        if r["result"] != "pass":
            continue
        m = info[r["doc"]]
        r["id"] = f"gz_{m['date']}_{r['doc'][-16:]}_p{r['page']}"
        r["split"] = split_of(r["doc"])
        passed.append(r)
    chosen = {"train": pick([r for r in passed if r["split"] == "train"], n_train, per_doc),
              "val": pick([r for r in passed if r["split"] == "val"], n_val, per_doc)}
    (out / "img").mkdir(parents=True, exist_ok=True)
    for split, rows in chosen.items():
        with open(out / f"{split}.jsonl", "w") as f:
            for r in sorted(rows, key=lambda r: r["id"]):
                m = info[r["doc"]]
                img = out / "img" / f"{r['id']}.png"
                if not img.exists():
                    with pymupdf.open(raw / m["file"]) as d:
                        d[r["page"] - 1].get_pixmap(matrix=pymupdf.Matrix(2, 2), alpha=False).save(img)
                f.write(json.dumps({"id": r["id"], "doc": r["doc"], "page": r["page"], "split": split,
                                    "image": f"img/{r['id']}.png", "image_area": 0.0, "target_md": r["target_md"],
                                    "elements": r["elements"],
                                    "meta": {"date": m["date"], "category": m["category"], "title": m["title"],
                                             "content_id": m.get("content_id", ""), "n_tables": r["n_tables"],
                                             "merged_tables": r["merged_tables"], "landscape": r["landscape"],
                                             "gate": r["gate"]}}, ensure_ascii=False) + "\n")
    stats = build_stats(results, passed, chosen, info)
    (out / "stats.json").write_text(json.dumps(stats, ensure_ascii=False, indent=1))
    return stats


def _dist(v: list[int]) -> dict:
    if not v:
        return {}
    q = statistics.quantiles(v, n=4) if len(v) > 1 else [v[0]] * 3
    hist = collections.Counter(min(x // 1000, 5) for x in v)
    return {"min": min(v), "p25": round(q[0]), "median": round(q[1]), "p75": round(q[2]), "max": max(v),
            "hist_k": {f"{k}k-{k + 1}k" if k < 5 else "5k+": hist[k] for k in sorted(hist)}}


def build_stats(results, passed, chosen, info) -> dict:
    res = collections.Counter(r["result"] for r in results)
    tbl_pages = sum(v for k, v in res.items() if k != "no_table")
    st = {"docs_scanned": len({r["doc"] for r in results}), "pages_scanned": len(results),
          "table_pages": tbl_pages, "passed": res["pass"],
          "pass_rate": round(res["pass"] / max(1, tbl_pages), 4),
          "results": dict(res.most_common()),
          "passed_docs": {s: len({r["doc"] for r in passed if r["split"] == s}) for s in ("train", "val")},
          "passed_pages": {s: sum(r["split"] == s for r in passed) for s in ("train", "val")}}
    for split, rows in chosen.items():
        st[split] = {"pages": len(rows), "docs": len({r["doc"] for r in rows}),
                     "by_category": dict(collections.Counter(info[r["doc"]]["category"] for r in rows).most_common()),
                     "by_year": dict(sorted(collections.Counter(info[r["doc"]]["date"][:4] for r in rows).items())),
                     "target_chars": _dist([len(r["target_md"]) for r in rows]),
                     "tables": sum(r["n_tables"] for r in rows),
                     "tables_with_merged_cells": sum(r["merged_tables"] for r in rows),
                     "pages_with_merged_cells": sum(r["merged_tables"] > 0 for r in rows),
                     "landscape": sum(r["landscape"] for r in rows),
                     "descs": sum(r["target_md"].count("<desc>") for r in rows)}
    return st


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("crawl", help="날짜별 목록 → 고시·공고 PDF 받기(이어하기)")
    c.add_argument("--dates", default="sample", help="'sample[:시작달:끝달:달마다:씨앗]', 'YYYYMMDD', 'YYYYMMDD-YYYYMMDD', 쉼표로 여럿")
    c.add_argument("--out", required=True)
    c.add_argument("--max-notices", type=int, default=2000, help="받은 PDF 가 이만큼이면 멈춘다(이전 실행분 포함)")
    c.add_argument("--per-date", type=int, default=8, help="날짜마다 받을 고시·공고 수 상한")
    c.add_argument("--benchmark-manifest", default="data/koocr/manifest.jsonl", help="뺄 벤치마크 쪽(id·slice 만 읽는다)")
    c.add_argument("--seed", type=int, default=0)
    b = sub.add_parser("build", help="표 쪽 → 쪽 이미지 + 정답(관문 통과분만)")
    b.add_argument("--raw", required=True)
    b.add_argument("--out", required=True)
    b.add_argument("--train", type=int, default=1200)
    b.add_argument("--val", type=int, default=60)
    b.add_argument("--per-doc", type=int, default=8, help="문서마다 고를 쪽 수 상한")
    b.add_argument("--scan", type=int, default=40, help="문서마다 살펴볼 쪽 수 상한(섞은 순서)")
    b.add_argument("--workers", type=int, default=6)
    a = ap.parse_args()
    if a.cmd == "crawl":
        st = crawl(parse_dates(a.dates), Path(a.out), a.max_notices, a.per_date, Path(a.benchmark_manifest), a.seed)
    else:
        st = build(Path(a.raw), Path(a.out), a.train, a.val, a.per_doc, a.scan, a.workers)
    print(json.dumps(st, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
