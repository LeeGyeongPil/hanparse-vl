"""평가 세트 만들기·Ollama 실행·채점 (D-003, D-009).

  uv run python -m hanparse_vl.bench build-gt --ds data/ds [--split test]          평가 분할 전체 → gt.json
  uv run python -m hanparse_vl.bench build-gt --ds data/ds --split val --dev 60    고정 dev 표본(표·그림·글 각 20쪽) → gt_dev.json
  uv run python -m hanparse_vl.bench build-gt --ds data/ds_asm --split test --name asm [--sample 40]  다른 데이터셋의 평가 분할 → gt_asm.json
  uv run python -m hanparse_vl.bench run --model qwen3.5:4b-q8_0 [--set dev]       Ollama 로 쪽마다 pred/<model>/<page>.md (이어하기)
  uv run python -m hanparse_vl.bench score --model ... [--set dev]                 글자 1-CER, 표 TEDS, 읽기 순서(Kendall τ)

평가 쪽은 dataset.py 가 고른 '깨끗한 쪽'이다(문서 블록 배정 100%, 블록이 한 쪽 안, 정렬 정밀도 0.9 이상).
"""
from __future__ import annotations

import argparse, base64, hashlib, html as htmllib, json, re, time, urllib.error, urllib.request
from html.parser import HTMLParser
from pathlib import Path

from rapidfuzz import fuzz
from rapidfuzz.distance import Levenshtein

from .describe import DESC, fact_score


BL = Path("data/bench")
WS = re.compile(r"\s+")
PUA = re.compile("[\ue000-\uf8ff\U000f0000-\U0010ffff]")  # HWP 글꼴 전용 기호(사용자 정의 영역): 이미지로는 코드값을 알 수 없다

_RULES = (
    "이 문서 쪽 이미지를 그대로 옮겨 적어라. 규칙:\n"
    "1. 보이는 글자를 빠짐없이, 사람이 읽는 순서대로 Markdown 으로 쓴다(다단이면 왼쪽 단을 끝까지 읽은 뒤 오른쪽 단).\n"
    "2. 표는 반드시 HTML <table> 로 쓰고, 병합된 칸은 rowspan/colspan 으로 표시한다.\n"
)
# 지시문 판(학습과 실행은 같은 판을 써야 한다). v2: 그림 속 글자(D-010), v3: + 차트는 제목과 수치 표(D-012a),
# v4: + 데이터 표·차트 뒤 <desc> 설명(D-013a)
PROMPTS = {
    "v2": _RULES + (
        "3. 사진·그림·차트·포스터 같은 이미지 영역은 <figure> 와 </figure> 사이 한 블록으로 감싸고, "
        "이미지 속 글자는 그 블록 안에 읽는 순서대로 옮겨 적는다(글자가 없으면 빈 블록).\n"
        "4. 그 밖의 설명·요약·인사말을 덧붙이지 말고 옮긴 내용만 출력한다."),
    "v3": _RULES + (
        "3. 사진·그림·포스터 같은 이미지 영역은 <figure> 와 </figure> 사이 한 블록으로 감싸고, "
        "이미지 속 글자는 그 블록 안에 읽는 순서대로 옮겨 적는다(글자가 없으면 빈 블록).\n"
        "4. 차트(막대·꺾은선·원 등)는 <figure> 블록 안에 제목을 한 줄로 쓰고, 그래프의 수치를 HTML <table> 로 옮긴다"
        "(첫 행은 구분과 계열 이름, 이후 행은 범주와 값).\n"
        "5. 그 밖의 설명·요약·인사말을 덧붙이지 말고 옮긴 내용만 출력한다."),
    "v4": _RULES + (
        "3. 사진·그림·포스터 같은 이미지 영역은 <figure> 와 </figure> 사이 한 블록으로 감싸고, "
        "이미지 속 글자는 그 블록 안에 읽는 순서대로 옮겨 적는다(글자가 없으면 빈 블록).\n"
        "4. 차트(막대·꺾은선·원 등)는 <figure> 블록 안에 제목을 한 줄로 쓰고, 그래프의 수치를 HTML <table> 로 옮긴다"
        "(첫 행은 구분과 계열 이름, 이후 행은 범주와 값).\n"
        "5. 숫자로 된 데이터 표와 차트 바로 뒤에는 <desc> 와 </desc> 사이에 가장 큰 값·가장 작은 값·증감 같은 "
        "핵심을 한두 문장으로 설명한다. 보이는 수치만 쓴다.\n"
        "6. 그 밖의 설명·요약·인사말을 덧붙이지 말고 옮긴 내용만 출력한다."),
}
PROMPT_DEFAULT = "v2"
PROMPT = PROMPTS[PROMPT_DEFAULT]
FIG = re.compile(r"<figure\b.*?(?:</figure>|\Z)", re.S | re.I)  # 그림 블록(속 글자 포함)은 본문 글자 채점에서 뺀다
FIG_INNER = re.compile(r"<figure\b[^>]*>(.*?)(?:</figure>|\Z)", re.S | re.I)


# ---------------- 정답 만들기 ----------------
def is_layout(e: dict) -> bool:
    """HWP 에서 표 기능으로 그린 레이아웃 상자인가(D-004 구조 규칙).

    1칸 표, 1행 표(머리말 줄), 비어 있지 않은 칸이 4개 이하인 표는 레이아웃 상자로 본다.
    레이아웃 상자는 글자 정확도로만 채점하고, 학습 정답에서도 표가 아닌 글로 낸다.
    """
    nonempty = sum(1 for c in e["cells"] if c["text"])
    return e["rows"] * e["cols"] == 1 or e["rows"] == 1 or nonempty <= 4


def gt_file(name: str) -> Path:
    """평가 세트 파일. test(전체 평가 분할)는 gt.json, 그 밖(dev 등)은 gt_<이름>.json."""
    return BL / ("gt.json" if name == "test" else f"gt_{name}.json")


def page_kind(r: dict) -> str:
    """dev 표본 층: 데이터 표가 있는 쪽 / 그림이 2% 이상인 쪽 / 글 쪽."""
    if any(e["type"] == "table" and not e.get("layout") for e in r["elements"]):
        return "table"
    return "figure" if r.get("image_area", 0) >= 0.02 else "text"


def build_gt_from_ds(ds: Path, split: str, dev: int = 0, name: str = "", sample: int = 0) -> None:
    """데이터셋 분할을 평가 세트로 쓴다. dev>0 이면 세 층(표·그림·글)에서 같은 수씩, 문서를 돌아가며 고른
    고정 표본만 쓴다(반복 실험용; 쪽 id 해시 순서라 다시 만들어도 같다)."""
    BL.mkdir(parents=True, exist_ok=True)
    rows = [json.loads(l) for l in open(ds / f"{split}.jsonl")]
    if dev:
        rows.sort(key=lambda r: hashlib.sha1(r["id"].encode()).hexdigest())
        chosen = []
        for kind in ("table", "figure", "text"):
            pool, docs, k = [r for r in rows if page_kind(r) == kind], set(), dev // 3
            for r in pool + pool:  # 첫 바퀴는 문서당 1쪽, 모자라면 둘째 바퀴에서 채운다
                if len([c for c in chosen if page_kind(c) == kind]) >= k:
                    break
                if r in chosen or (r["doc"] in docs and len(docs) < len({x["doc"] for x in pool})):
                    continue
                chosen.append(r); docs.add(r["doc"])
        rows = chosen
    elif sample:  # 층 없이 문서를 돌아가며 고른 고정 표본(쪽 id 해시 순서)
        rows.sort(key=lambda r: hashlib.sha1(r["id"].encode()).hexdigest())
        by_doc: dict[str, list] = {}
        for r in rows:
            by_doc.setdefault(r["doc"], []).append(r)
        queues, rows = list(by_doc.values()), []
        while len(rows) < sample and any(queues):
            for q in queues:
                if q and len(rows) < sample:
                    rows.append(q.pop(0))
    gt = [{"id": r["id"], "doc": r["doc"], "page": r["page"], "image": str((ds / r["image"]).resolve()),
           "image_area": r.get("image_area", 0.0), "kind": page_kind(r), "elements": r["elements"]} for r in rows]
    name = name or ("dev" if dev else split)
    json.dump(gt, open(gt_file(name), "w"), ensure_ascii=False, indent=1)
    print(f"{name} ({split}): pages {len(gt)} from {len({g['doc'] for g in gt})} docs, data tables "
          f"{sum(e['type'] == 'table' and not e.get('layout') for g in gt for e in g['elements'])}, "
          f"kinds {dict((k, sum(g['kind'] == k for g in gt)) for k in ('table', 'figure', 'text'))}")


# ---------------- 실행 ----------------
def pred_dir(model: str, tag: str = "") -> Path:
    return BL / "pred" / (model.replace(":", "_") + (f"__{tag}" if tag else ""))


def run(model: str, host: str, think: bool, tag: str = "", gset: str = "test") -> None:
    gt = json.load(open(gt_file(gset)))
    out = pred_dir(model, tag); out.mkdir(parents=True, exist_ok=True)
    stats = []
    for pg in gt:
        f = out / f"{pg['id']}.md"
        if f.exists():
            continue
        img = base64.b64encode(Path(pg.get("image") or BL / "img" / f"{pg['id']}.png").read_bytes()).decode()
        body = {"model": model, "stream": True, "think": think,
                "options": {"temperature": 0, "num_ctx": 16384, "num_predict": 6000},
                "messages": [{"role": "user", "content": PROMPT, "images": [img]}]}
        req = urllib.request.Request(f"{host}/api/chat", data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json"})
        t0 = time.time(); parts, resp, aborted = [], {}, None
        # 스트리밍으로 받아, 반복 루프로 중단(500 또는 error 줄)돼도 그때까지의 출력을 남긴다
        try:
            with urllib.request.urlopen(req, timeout=1800) as r:
                for line in r:
                    ev = json.loads(line)
                    if "error" in ev:
                        aborted = ev["error"]; break
                    parts.append(ev.get("message", {}).get("content", ""))
                    if ev.get("done"):
                        resp = ev
        except urllib.error.HTTPError as e:
            aborted = f"HTTP {e.code}: {e.read()[:200]!r}"
        resp.setdefault("message", {})["content"] = "".join(parts)
        dt = time.time() - t0
        f.write_text(resp["message"]["content"])
        st = {"id": pg["id"], "sec": round(dt, 1), "eval_count": resp.get("eval_count"),
              "prompt_eval_count": resp.get("prompt_eval_count"), "aborted": aborted,
              "chars": len(resp["message"]["content"])}
        stats.append(st); print(st, flush=True)
        with open(out / "_stats.jsonl", "a") as fh:
            fh.write(json.dumps(st) + "\n")


# ---------------- 채점 ----------------
TABLE_BLOCK = re.compile(r"<table\b.*?</table>", re.S | re.I)


def compact_tables(md: str) -> str:
    """표 안의 생략 가능한 닫는 태그(</td>·</th>·</tr>)와 태그 사이 공백을 뺀다. 행마다 줄바꿈은 남긴다(되풀이 감지용).
    HTML5 에서 같은 표를 뜻하고, 표 토큰이 약 30% 준다(사용자 제안 시험, D-023)."""
    def one(m):
        t = re.sub(r"</t[dhr]>", "", re.sub(r">\s+<", "><", m.group(0)), flags=re.I)
        return re.sub(r"<tr\b", "\n<tr", t, flags=re.I)
    return TABLE_BLOCK.sub(one, md)


def expand_tables(md: str) -> str:
    """compact_tables 로 줄인 표에 닫는 태그를 되돌린다. 이미 닫힌 표는 그대로다."""
    def one(m):
        out, cell, row = [], None, False
        for tok in re.split(r"(</?(?:table|tr|td|th)\b[^>]*>)", m.group(0), flags=re.I):
            low = tok.lower()
            name = re.match(r"</?(table|tr|td|th)\b", low)
            if name:
                end, tag = low.startswith("</"), name.group(1)
                if cell and (tag in ("td", "th", "tr", "table")):
                    if not (end and tag == cell):
                        out.append(f"</{cell}>")
                    cell = None
                    if end and tag in ("td", "th"):
                        out.append(tok); continue
                if row and (tag == "tr" or tag == "table"):
                    if not (end and tag == "tr"):
                        out.append("</tr>")
                    row = False
                    if end and tag == "tr":
                        out.append(tok); continue
                if end and tag in ("td", "th", "tr"):
                    continue  # 짝 없는 닫는 태그는 버린다
                if not end and tag == "tr": row = True
                if not end and tag in ("td", "th"): cell = tag
            out.append(tok)
        return "".join(out)
    return TABLE_BLOCK.sub(one, md)


def span_num(v: str | None) -> int:
    """rowspan·colspan 값. HTML 규칙처럼 앞쪽 숫자만 읽는다(따옴표를 빠뜨린 깨진 태그에서도 멈추지 않게). 없거나 숫자가 아니면 1, 상한 1000."""
    m = re.match(r"\s*\+?(\d+)", v or "")
    return min(int(m[1]), 1000) if m else 1


class TableParser(HTMLParser):
    """HTML <table> 들을 [[(text, rowspan, colspan), ...] 행...] 으로. 닫는 태그가 생략된 칸·행도 읽는다."""
    def __init__(self):
        super().__init__(); self.tables, self.row, self.cell, self.span = [], None, None, (1, 1)
    def _close_cell(self):
        if self.cell is not None and self.row is not None:
            self.row.append((canon("".join(self.cell)), *self.span))
        self.cell = None
    def handle_starttag(self, tag, attrs):
        a = dict(attrs)
        if tag in ("table", "tr", "td", "th"): self._close_cell()
        if tag == "table": self.tables.append([]); self.row = None
        elif tag == "tr" and self.tables: self.row = []; self.tables[-1].append(self.row)
        elif tag in ("td", "th") and self.row is not None:
            self.cell = []; self.span = (span_num(a.get("rowspan")), span_num(a.get("colspan")))
    def handle_endtag(self, tag):
        if tag in ("td", "th", "tr", "table"): self._close_cell()
        if tag in ("tr", "table"): self.row = None
    def handle_data(self, data):
        if self.cell is not None: self.cell.append(data)


def md_tables_to_html(md: str) -> str:
    """모델이 지시를 어기고 낸 Markdown 파이프 표도 공정하게 채점하도록 HTML 로 바꾼다(병합 없음)."""
    out, buf = [], []
    def flush():
        rows = [r for r in buf if not re.fullmatch(r"\|?\s*:?-{2,}.*", r.strip())]
        if rows:
            out.append("<table>" + "".join("<tr>" + "".join(f"<td>{htmllib.escape(c.strip())}</td>"
                       for c in r.strip().strip("|").split("|")) + "</tr>" for r in rows) + "</table>")
        buf.clear()
    for line in md.splitlines():
        if line.strip().startswith("|"):
            buf.append(line)
        else:
            flush(); out.append(line)
    flush()
    return "\n".join(out)


TAG = re.compile(r"</?(?:table|thead|tbody|tfoot|tr|td|th|br|p|div|span|b|i|u|strong|em|sup|sub|h[1-6]|ul|ol|li|img|caption|figure|figcaption|hr)\b[^>]*>", re.I)
SYM = re.compile(r"[#*`|>\-_~]")


def canon(s: str) -> str:
    """정답·예측에 똑같이 적용: 공백 제거 + Markdown 과 겹치는 기호 제거(각주 *·대시 등은 양쪽에서 같이 빠진다)
    + 사용자 정의 영역 글자 제거."""
    return WS.sub("", SYM.sub("", PUA.sub("", s)))


def plain(md: str) -> str:
    s = TAG.sub("", md)
    s = re.sub(r"(?m)^\s*-\s*\d+\s*-\s*$", "", s)          # 쪽 번호 "- 1 -"
    return canon(htmllib.unescape(s))


def gt_text(pg, figures: bool = False) -> str:
    """정답 글. figures=True 면 그림 속 글자(OCR 가짜 정답, D-010)를 그 자리에 넣는다."""
    parts = []
    for e in pg["elements"]:
        if e["type"] == "figure":
            if figures:
                parts.append(e.get("text", ""))
            continue
        parts.append(e["text"] if e["type"] == "para" else "".join(c["text"] for c in e["cells"]))
    return canon("".join(parts))


# --- TEDS (PubTabNet 방식: 구조 + 칸 내용 편집거리) ---
from apted import APTED, Config


class Node:
    def __init__(self, tag, colspan=1, rowspan=1, content=""):
        self.tag, self.colspan, self.rowspan, self.content, self.children = tag, colspan, rowspan, content, []


class TedsConfig(Config):
    def rename(self, a, b):
        if a.tag != b.tag or a.colspan != b.colspan or a.rowspan != b.rowspan:
            return 1.0
        if a.tag == "td":
            if not a.content and not b.content:
                return 0.0
            return Levenshtein.normalized_distance(a.content, b.content)
        return 0.0
    def children(self, n):
        return n.children


def tree(rows) -> tuple[Node, int]:
    root = Node("table"); n = 1
    for r in rows:
        tr = Node("tr"); root.children.append(tr); n += 1
        for text, rs, cs in r:
            tr.children.append(Node("td", cs, rs, text)); n += 1
    return root, n


def teds(pred_rows, gt_rows) -> float:
    a, na = tree(pred_rows); b, nb = tree(gt_rows)
    dist = APTED(a, b, TedsConfig()).compute_edit_distance()
    return max(0.0, 1 - dist / max(na, nb))


def gt_rows(e) -> list:
    rows = [[] for _ in range(e["rows"])]
    for c in sorted(e["cells"], key=lambda c: (c["r"], c["c"])):
        if c["r"] < len(rows):
            rows[c["r"]].append((canon(c["text"]), c["rs"], c["cs"]))
    return [r for r in rows if r]


def table_grid(rows) -> list[list[str]]:
    """TableParser 행(글자, rowspan, colspan)을 병합 칸을 펼친 글자 격자로."""
    g: dict[tuple[int, int], str] = {}
    for i, r in enumerate(rows):
        j = 0
        for text, rs, cs in r:
            while (i, j) in g:
                j += 1
            for a in range(rs):
                for b in range(cs):
                    g[(i + a, j + b)] = text
            j += cs
    if not g:
        return []
    R, C = max(k[0] for k in g) + 1, max(k[1] for k in g) + 1
    return [[g.get((i, j), "") for j in range(C)] for i in range(R)]


def chart_score(raw: str, el: dict, tol_label: float = 0.01, tol_read: float = 0.05) -> float:
    """차트 → 표 수치 일치(D-012). 정답 (범주, 계열, 값) 마다 예측 표에서 범주·계열 이름이 맞는 칸(행·열 어느 방향이든)을
    찾아 값이 허용 오차 안이면 맞음. 값이 그림에 적혀 있으면 1%, 눈금으로 읽어야 하면 5%. 계열이 하나면 계열 이름은 보지 않는다."""
    from .charts import num as cnum
    tp = TableParser(); tp.feed(md_tables_to_html(raw))
    grids = [g for g in (table_grid(t) for t in tp.tables if t) if g]  # 칸 수가 0 인 깨진 표는 뺀다
    tol = tol_label if el.get("labels") else tol_read
    triples = [(c, s[0], s[1][i]) for s in el["series"] for i, c in enumerate(el["cats"])]
    if not grids or not triples:
        return 0.0
    def find(g, key, axis):  # axis 0: 첫 열(행 이름), 1: 첫 행(열 이름)
        names = [r[0] for r in g] if axis == 0 else g[0]
        best = max(range(len(names)), key=lambda i: fuzz.ratio(canon(key), canon(names[i])))
        return best if fuzz.ratio(canon(key), canon(names[best])) >= 70 else None
    best_ok = 0
    for g in grids:
        ok = 0
        for cat, ser, v in triples:
            hit = None
            for ax_c, ax_s in ((0, 1), (1, 0)):
                ci = find(g, cat, ax_c)
                if ci is None:
                    continue
                if len(el["series"]) == 1:
                    cells = g[ci][1:] if ax_c == 0 else [r[ci] for r in g[1:]]
                    vals = [x for x in (cnum(c) for c in cells) if x is not None]
                    hit = vals[0] if vals else None
                else:
                    si = find(g, ser, ax_s)
                    if si is not None:
                        hit = cnum(g[ci][si] if ax_c == 0 else g[si][ci])
                if hit is not None:
                    break
            ok += hit is not None and abs(hit - v) <= tol * max(abs(v), 1e-9)
        best_ok = max(best_ok, ok)
    return best_ok / len(triples)


def para_positions(paras: list[str], pt: str, min_len: int = 8) -> list[tuple[int, int]]:
    """순서 채점용: 정답 문단(정규화 글) 번호 → 예측 글 안 시작 위치.
    똑같은 글이 예측에 여러 번 나오면(회의록의 같은 의원 명단, 줄 경계에 걸친 같은 이름 줄 등) 정답 전체와 예측 전체를
    정렬했을 때 기대되는 위치에 가장 가까운 곳을 고른다 — 같은 글 중 어느 것인지는 화면으로도 가릴 수 없으므로.
    한 곳에만 있으면 그곳(옮겨 쓴 문단은 옮긴 자리로 잡혀 순서 오류로 센다). 똑같은 글이 없을 때만 비슷한 곳(80점 이상)."""
    starts, acc = [], 0
    for et in paras:
        starts.append(acc); acc += len(et)
    gmap = None
    out = []
    for k, et in enumerate(paras):
        if len(et) < min_len:
            continue
        hits, i = [], pt.find(et)
        while i >= 0:
            hits.append(i); i = pt.find(et, i + 1)
        if len(hits) == 1:
            out.append((k, hits[0]))
        elif hits:
            if gmap is None:
                gmap = _char_map("".join(paras), pt)
            want = gmap[starts[k]]
            out.append((k, min(hits, key=lambda h: abs(h - want))))
        else:  # 비슷한 곳: 기대 위치 근처를 먼저 보고, 없으면 전체에서(멀리 옮긴 문단은 그 자리로 잡힌다)
            if gmap is None:
                gmap = _char_map("".join(paras), pt)
            w = max(30, len(et))
            lo = max(0, gmap[starts[k]] - w)
            al = fuzz.partial_ratio_alignment(et, pt[lo: gmap[starts[k]] + len(et) + w], score_cutoff=80)
            if al:
                out.append((k, lo + al.dest_start))
                continue
            al = fuzz.partial_ratio_alignment(et, pt, score_cutoff=80)
            if al:
                out.append((k, al.dest_start))
    return out


def _char_map(a: str, b: str) -> list[int]:
    """a 의 글자 위치 → 전체 정렬(편집 거리)에서 대응하는 b 의 위치."""
    m = [0] * (len(a) + 1)
    for tag, i1, i2, j1, j2 in Levenshtein.opcodes(a, b):
        for i in range(i1, i2):
            m[i] = j1 + (min(i - i1, j2 - j1 - 1) if j2 > j1 else 0)
    m[len(a)] = len(b)
    return m


CLUSTER_ID = re.compile(r"^[A-Za-z0-9]+_(\d{6,})_p\d+")


def cluster_of(pid: str) -> str:
    """쪽 id 의 원문서 번호(없으면 쪽 id 자신)."""
    m = CLUSTER_ID.match(pid)
    return m.group(1) if m else pid


def _cluster_sums(e: list[float], clusters: list[str]) -> list[float]:
    acc: dict[str, float] = {}
    for x, c in zip(e, clusters):
        acc[c] = acc.get(c, 0.0) + x
    return list(acc.values())


def cluster_se_mean(values: list, clusters: list) -> float | None:
    """평균의 군집 로버스트 표준오차(군집 = 원문서). 군집이 2개 미만이면 None. None 값은 건너뛴다."""
    pairs = [(v, c) for v, c in zip(values, clusters) if v is not None]
    if not pairs:
        return None
    n = len(pairs); m = sum(v for v, _ in pairs) / n
    sums = _cluster_sums([v - m for v, _ in pairs], [c for _, c in pairs])
    g = len(sums)
    if g < 2:
        return None
    return (g / (g - 1) * sum(x * x for x in sums)) ** 0.5 / n


def cluster_se_ratio(a: list, b: list, clusters: list) -> float | None:
    """비율 Σa/Σb 의 군집 로버스트 표준오차. 군집이 2개 미만이거나 Σb 가 0 이면 None."""
    sb = sum(b)
    if not sb:
        return None
    r = sum(a) / sb
    sums = _cluster_sums([x - r * y for x, y in zip(a, b)], list(clusters))
    g = len(sums)
    if g < 2:
        return None
    return (g / (g - 1) * sum(x * x for x in sums)) ** 0.5 / sb


def score(model: str, tag: str = "", gset: str = "test") -> None:
    gt = json.load(open(gt_file(gset)))
    pdir = pred_dir(model, tag)
    per = []
    for pg in gt:
        f = pdir / f"{pg['id']}.md"
        if not f.exists():
            continue
        raw_all = f.read_text()
        n_desc, claims, claims_ok = fact_score(raw_all, pg["elements"])  # 설명 사실 정확도(D-013, D-044)
        _, _, claims_ok_strict = fact_score(raw_all, pg["elements"], strict=True)  # D-044 이전 규칙(참고)
        want_desc = sum(bool(e.get("desc")) for e in pg["elements"]) + sum(e["type"] == "chart" for e in pg["elements"])
        dfields = {"descs": n_desc, "want_descs": want_desc, "claims": claims, "claims_ok": claims_ok,
                   "claims_ok_strict": claims_ok_strict}
        raw = DESC.sub("", raw_all)  # 설명은 전사 채점에서 뺀다
        charts = [e for e in pg["elements"] if e["type"] == "chart"]
        if charts:  # 차트 세트: 수치 일치만 본다
            per.append({"id": pg["id"], "chart": round(chart_score(raw, charts[0]), 4), "kind": charts[0]["kind"],
                        "labels": charts[0]["labels"], **dfields,
                        "cluster": cluster_of(pg["id"]), "source": "synth" if "synth" in pg["id"] else "real"})
            continue
        n_fig = len(FIG.findall(raw))
        md = md_tables_to_html(FIG.sub("", raw))
        pt, gtt = plain(md), gt_text(pg)
        text_score = max(0.0, 1 - Levenshtein.distance(pt, gtt) / max(len(gtt), 1))
        # 그림 속 글자(D-010, 가짜 정답): 그림 블록 안 글자끼리, 그리고 블록 표시와 상관없이 쪽 전체 글자로도 본다
        gfig = canon("".join(e.get("text", "") for e in pg["elements"] if e["type"] == "figure"))
        pfig = plain("".join(FIG_INNER.findall(raw)))
        fig_score = max(0.0, 1 - Levenshtein.distance(pfig, gfig) / len(gfig)) if len(gfig) >= 10 else None
        gall = gt_text(pg, figures=True)
        pall = plain(md_tables_to_html(FIG_INNER.sub(lambda m: "\n" + m.group(1) + "\n", raw)))
        all_score = max(0.0, 1 - Levenshtein.distance(pall, gall) / max(len(gall), 1))
        # 표: 정답 표마다 가장 비슷한 예측 표(1:1, 탐욕)와 TEDS. 못 찾으면 0
        tp = TableParser(); tp.feed(md); preds = [t for t in tp.tables if t]
        tscores, used = [], set()
        for e in (e for e in pg["elements"] if e["type"] == "table" and not e.get("layout", is_layout(e))):
            g = gt_rows(e); gtxt = "".join(c[0] for r in g for c in r)
            cand = [(fuzz.ratio(gtxt, "".join(c[0] for r in p for c in r)), i) for i, p in enumerate(preds) if i not in used]
            if cand and max(cand)[0] > 30:
                _, i = max(cand); used.add(i); tscores.append(teds(preds[i], g))
            else:
                tscores.append(0.0)
        # 순서: 8자 이상 문단의 예측 내 위치로 Kendall τ
        pos = para_positions([canon(x["text"]) for x in pg["elements"] if x["type"] == "para"], pt)
        conc = disc = 0
        for i in range(len(pos)):
            for j in range(i + 1, len(pos)):
                conc += pos[i][1] < pos[j][1]; disc += pos[i][1] > pos[j][1]
        tau = (conc - disc) / (conc + disc) if conc + disc else None
        per.append({"id": pg["id"], "text": round(text_score, 4), "tables": tscores, "order_tau": tau,
                    "n_tables": len(tscores), "pred_tables": len(preds), "image_area": pg.get("image_area", 0.0),
                    "figures": sum(e["type"] == "figure" for e in pg["elements"]), "pred_figures": n_fig,
                    "fig_text": None if fig_score is None else round(fig_score, 4), "all_text": round(all_score, 4),
                    **dfields})
    def mean(xs):
        xs = [x for x in xs if x is not None]; return round(sum(xs) / len(xs), 4) if xs else None
    claims = sum(p["claims"] for p in per)
    desc_agg = {"desc_wanted": sum(p["want_descs"] for p in per), "desc_written": sum(p["descs"] for p in per),
                "desc_claims": claims,
                "desc_fact_acc": round(sum(p["claims_ok"] for p in per) / claims, 4) if claims else None,
                "desc_fact_acc_strict": round(sum(p["claims_ok_strict"] for p in per) / claims, 4) if claims else None}
    if per and "chart" in per[0]:
        agg = {"model": model, "pages": len(per), "chart_value_acc": mean([p["chart"] for p in per]), **desc_agg,
               "with_labels": mean([p["chart"] for p in per if p["labels"]]),
               "without_labels": mean([p["chart"] for p in per if not p["labels"]]),
               "by_kind": {k: mean([p["chart"] for p in per if p["kind"] == k]) for k in sorted({p["kind"] for p in per})}}
        def r4(x):
            return None if x is None else round(x, 4)
        def stats(ps):
            cl = [p["cluster"] for p in ps]; ca = [p["claims_ok"] for p in ps]; cb = [p["claims"] for p in ps]
            return {"pages": len(ps), "clusters": len(set(cl)), "chart_value_acc": mean([p["chart"] for p in ps]),
                    "chart_value_se": r4(cluster_se_mean([p["chart"] for p in ps], cl)),
                    "desc_claims": sum(cb), "desc_fact_acc": round(sum(ca) / sum(cb), 4) if sum(cb) else None,
                    "desc_fact_se": r4(cluster_se_ratio(ca, cb, cl))}
        full = stats(per)
        agg.update({"desc_claims_ok": sum(p["claims_ok"] for p in per), "clusters": full["clusters"],
                    "chart_value_se": full["chart_value_se"], "desc_fact_se": full["desc_fact_se"],
                    "by_source": {s_: stats([p for p in per if p["source"] == s_])
                                  for s_ in ("real", "synth") if any(p["source"] == s_ for p in per)}})
        json.dump({"agg": agg, "pages": per}, open(pdir / f"_score_{gset}.json", "w"), ensure_ascii=False, indent=1)
        print(json.dumps(agg, ensure_ascii=False, indent=1))
        return
    allt = [t for p in per for t in p["tables"]]
    agg = {"model": model, "pages": len(per), "text_1mCER": mean([p["text"] for p in per]),
           "table_TEDS": mean(allt), "data_tables": len(allt), "tables_found": sum(t > 0 for t in allt),
           "order_tau": mean([p["order_tau"] for p in per]),
           # 그림이 쪽의 2% 미만인 '글 쪽'만의 글자 점수(그림 속 글자 영향 없이 보기 위해)
           "text_pages": sum(p["image_area"] < 0.02 for p in per),
           "text_1mCER_text_pages": mean([p["text"] for p in per if p["image_area"] < 0.02]),
           "figures": sum(p["figures"] for p in per), "pred_figures": sum(p["pred_figures"] for p in per),
           # 그림 속 글자는 OCR 가짜 정답 기준(D-010). all = 본문 + 그림 글자 전체
           "fig_text_pages": sum(p.get("fig_text") is not None for p in per),
           "fig_text_1mCER": mean([p.get("fig_text") for p in per]),
           "all_text_1mCER": mean([p["all_text"] for p in per]), **desc_agg}
    cf = gt_file(gset).parent / f"contam_{gset}.json"  # contam.py 가 만든 학습 겹침 표(있을 때만)
    if cf.exists():
        ct = json.load(open(cf)); bad = set(ct.get("contaminated", []))
        agg.update({"contam_pages": sum(p["id"] in bad for p in per), "clean_pages": sum(p["id"] not in bad for p in per),
                    "text_1mCER_clean": mean([p["text"] for p in per if p["id"] not in bad]),
                    "contam_train": ct.get("train")})
    json.dump({"agg": agg, "pages": per}, open(pdir / ("_score.json" if gset == "test" else f"_score_{gset}.json"), "w"), ensure_ascii=False, indent=1)
    print(json.dumps(agg, ensure_ascii=False, indent=1))


def main() -> None:
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    b = sp.add_parser("build-gt")
    b.add_argument("--ds", default="data/ds", help="데이터셋 폴더(dataset.py 출력)")
    b.add_argument("--split", default="test")
    b.add_argument("--dev", type=int, default=0, help="0 이 아니면 이 쪽 수의 층화 고정 표본만(이름 dev)")
    b.add_argument("--name", default="", help="평가 세트 이름(gt_<이름>.json). 비우면 dev 또는 분할 이름")
    b.add_argument("--sample", type=int, default=0, help="0 이 아니면 문서를 돌아가며 고른 이 쪽 수의 고정 표본만")
    r = sp.add_parser("run"); r.add_argument("--model", required=True); r.add_argument("--host", default="http://localhost:11434")
    r.add_argument("--think", action="store_true")
    s = sp.add_parser("score"); s.add_argument("--model", required=True)
    for x in (r, s):
        x.add_argument("--tag", default="", help="같은 모델의 다른 실행(프롬프트·어댑터 등)을 pred/<model>__<tag> 에 따로 둔다")
        x.add_argument("--set", default="test", help="평가 세트: test(gt.json) 또는 dev(gt_dev.json)")
    a = ap.parse_args()
    if a.cmd == "build-gt": build_gt_from_ds(Path(a.ds), a.split, a.dev, a.name, a.sample)
    elif a.cmd == "run": run(a.model, a.host, a.think, a.tag, a.set)
    else: score(a.model, a.tag, a.set)

if __name__ == "__main__":
    main()
