"""원본 모델 기준선 측정 (D-003).

  uv run python -m hanparse_vl.bench build-gt [--n 50]        정렬 결과에서 '깨끗한 쪽'을 골라 쪽 이미지 + 쪽 정답(gt.json)을 만든다
  uv run python -m hanparse_vl.bench run --model qwen3.5:4b-q8  Ollama 로 쪽마다 변환 결과(pred/<model>/<page>.md)를 만든다(이어하기)
  uv run python -m hanparse_vl.bench score --model ...          글자 1-CER, 표 TEDS, 읽기 순서(Kendall τ)를 잰다

깨끗한 쪽: 문서 블록 배정 100%, 그 쪽에 놓인 블록이 모두 한 쪽 안에 있고 정밀도(상자 안 글자 유사도) 0.9 이상.
"""
from __future__ import annotations

import argparse, base64, html as htmllib, json, re, time, urllib.error, urllib.request
from html.parser import HTMLParser
from pathlib import Path

import pypdfium2 as pdfium
from rapidfuzz import fuzz
from rapidfuzz.distance import Levenshtein

from .align import hwp_blocks, pdf_stream

RAW = Path("data/raw")
BL = Path("data/bench")
WS = re.compile(r"\s+")

PROMPT = (
    "이 문서 쪽 이미지를 그대로 옮겨 적어라. 규칙:\n"
    "1. 보이는 글자를 빠짐없이, 사람이 읽는 순서대로 Markdown 으로 쓴다(다단이면 왼쪽 단을 끝까지 읽은 뒤 오른쪽 단).\n"
    "2. 표는 반드시 HTML <table> 로 쓰고, 병합된 칸은 rowspan/colspan 으로 표시한다.\n"
    "3. 사진·그림·차트·포스터 같은 이미지 영역은 <figure>이미지 내용 한두 문장 설명</figure> 한 블록으로 쓰고, "
    "이미지 속 글자는 본문으로 옮기지 않는다.\n"
    "4. 그 밖의 설명·요약·인사말을 덧붙이지 말고 옮긴 내용만 출력한다."
)
FIG = re.compile(r"<figure\b.*?(?:</figure>|\Z)", re.S | re.I)  # 그림 블록(설명 포함)은 글자 채점에서 뺀다


# ---------------- 정답 만들기 ----------------
def is_layout(e: dict) -> bool:
    """HWP 에서 표 기능으로 그린 레이아웃 상자인가(D-004 구조 규칙).

    1칸 표, 1행 표(머리말 줄), 비어 있지 않은 칸이 4개 이하인 표는 레이아웃 상자로 본다.
    레이아웃 상자는 글자 정확도로만 채점하고, 학습 정답에서도 표가 아닌 글로 낸다.
    """
    nonempty = sum(1 for c in e["cells"] if c["text"])
    return e["rows"] * e["cols"] == 1 or e["rows"] == 1 or nonempty <= 4


def build_gt_from_ds(ds: Path, split: str) -> None:
    """데이터셋 분할(기본 test)을 그대로 평가 쪽 세트로 쓴다."""
    BL.mkdir(parents=True, exist_ok=True)
    rows = [json.loads(l) for l in open(ds / f"{split}.jsonl")]
    gt = [{"id": r["id"], "doc": r["doc"], "page": r["page"], "image": str((ds / r["image"]).resolve()),
           "image_area": r.get("image_area", 0.0), "elements": r["elements"]} for r in rows]
    json.dump(gt, open(BL / "gt.json", "w"), ensure_ascii=False, indent=1)
    print(f"{split}: pages {len(gt)} from {len({g['doc'] for g in gt})} docs, data tables "
          f"{sum(e['type'] == 'table' and not e.get('layout') for g in gt for e in g['elements'])}")


def build_gt(n: int) -> None:
    purity = json.load(open(RAW.parent / "purity.json"))
    sim = {(d, i): s for d, i, _t, _l, _p, s in purity}
    BL.mkdir(parents=True, exist_ok=True); (BL / "img").mkdir(exist_ok=True)
    pages = []
    summary = {d["doc"]: d for d in json.load(open(RAW / "summary.json"))["docs"]}
    for d in sorted(p for p in RAW.iterdir() if (p / "align.json").exists()):
        if summary[d.name].get("block_cov") != 1.0:
            continue
        al = json.load(open(d / "align.json"))["blocks"]
        blocks = hwp_blocks(d / "doc.hwpx")
        by_page: dict[int, list] = {}
        for r in al:
            if r.get("skip") or not r.get("matched"):
                continue
            for p in r["bbox"]:
                by_page.setdefault(int(p), []).append(r)
        for p, rs in sorted(by_page.items()):
            if any(len(r["pages"]) != 1 or sim.get((d.name, r["idx"]), 0) < 0.9 for r in rs):
                continue
            els = []
            for r in rs:  # HWP 순서 = 정답 읽기 순서
                b = blocks[r["idx"]]
                if b["type"] == "table":
                    el = {"type": "table", "rows": b["rows"], "cols": b["cols"], "cells": b["cells"]}
                    el["layout"] = is_layout(el)
                    els.append(el)
                else:
                    els.append({"type": "para", "text": b["text"]})
            pid = f"{d.name}_p{p + 1}"
            pdf = pdfium.PdfDocument(str(d / "doc.pdf"))
            pdf[p].render(scale=2).to_pil().convert("RGB").save(BL / "img" / f"{pid}.png")
            pdf.close()
            pages.append({"id": pid, "doc": d.name, "page": p + 1, "elements": els})
    # 문서 하나에 몰리지 않게 문서별로 돌아가며 n 쪽을 고른다
    by_doc: dict[str, list] = {}
    for pg in pages:
        by_doc.setdefault(pg["doc"], []).append(pg)
    chosen, k = [], 0
    while len(chosen) < n and any(by_doc.values()):
        for doc in list(by_doc):
            if by_doc[doc] and len(chosen) < n:
                chosen.append(by_doc[doc].pop(0))
    json.dump(chosen, open(BL / "gt.json", "w"), ensure_ascii=False, indent=1)
    print(f"clean pages {len(pages)}, chosen {len(chosen)} from {len({c['doc'] for c in chosen})} docs, "
          f"tables {sum(e['type'] == 'table' for c in chosen for e in c['elements'])}")


# ---------------- 실행 ----------------
def pred_dir(model: str, tag: str = "") -> Path:
    return BL / "pred" / (model.replace(":", "_") + (f"__{tag}" if tag else ""))


def run(model: str, host: str, think: bool, tag: str = "") -> None:
    gt = json.load(open(BL / "gt.json"))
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
class TableParser(HTMLParser):
    """HTML <table> 들을 [[(text, rowspan, colspan), ...] 행...] 으로."""
    def __init__(self):
        super().__init__(); self.tables, self.row, self.cell, self.span = [], None, None, (1, 1)
    def handle_starttag(self, tag, attrs):
        a = dict(attrs)
        if tag == "table": self.tables.append([])
        elif tag == "tr" and self.tables: self.row = []; self.tables[-1].append(self.row)
        elif tag in ("td", "th") and self.row is not None:
            self.cell = []; self.span = (int(a.get("rowspan", 1) or 1), int(a.get("colspan", 1) or 1))
    def handle_endtag(self, tag):
        if tag in ("td", "th") and self.cell is not None and self.row is not None:
            self.row.append((canon("".join(self.cell)), *self.span)); self.cell = None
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
    """정답·예측에 똑같이 적용: 공백 제거 + Markdown 과 겹치는 기호 제거(각주 *·대시 등은 양쪽에서 같이 빠진다)."""
    return WS.sub("", SYM.sub("", s))


def plain(md: str) -> str:
    s = TAG.sub("", md)
    s = re.sub(r"(?m)^\s*-\s*\d+\s*-\s*$", "", s)          # 쪽 번호 "- 1 -"
    return canon(htmllib.unescape(s))


def gt_text(pg) -> str:
    parts = []
    for e in pg["elements"]:
        if e["type"] == "figure":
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


def score(model: str, tag: str = "") -> None:
    gt = json.load(open(BL / "gt.json"))
    pdir = pred_dir(model, tag)
    per = []
    for pg in gt:
        f = pdir / f"{pg['id']}.md"
        if not f.exists():
            continue
        raw = f.read_text()
        n_fig = len(FIG.findall(raw))
        md = md_tables_to_html(FIG.sub("", raw))
        pt, gtt = plain(md), gt_text(pg)
        text_score = max(0.0, 1 - Levenshtein.distance(pt, gtt) / max(len(gtt), 1))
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
        pos = []
        for k, e in enumerate(x for x in pg["elements"] if x["type"] == "para"):
            et = canon(e["text"])
            if len(et) >= 8:
                al = fuzz.partial_ratio_alignment(et, pt, score_cutoff=80)
                if al: pos.append((k, al.dest_start))
        conc = disc = 0
        for i in range(len(pos)):
            for j in range(i + 1, len(pos)):
                conc += pos[i][1] < pos[j][1]; disc += pos[i][1] > pos[j][1]
        tau = (conc - disc) / (conc + disc) if conc + disc else None
        per.append({"id": pg["id"], "text": round(text_score, 4), "tables": tscores, "order_tau": tau,
                    "n_tables": len(tscores), "pred_tables": len(preds), "image_area": pg.get("image_area", 0.0),
                    "figures": sum(e["type"] == "figure" for e in pg["elements"]), "pred_figures": n_fig})
    def mean(xs):
        xs = [x for x in xs if x is not None]; return round(sum(xs) / len(xs), 4) if xs else None
    allt = [t for p in per for t in p["tables"]]
    agg = {"model": model, "pages": len(per), "text_1mCER": mean([p["text"] for p in per]),
           "table_TEDS": mean(allt), "data_tables": len(allt), "tables_found": sum(t > 0 for t in allt),
           "order_tau": mean([p["order_tau"] for p in per]),
           # 그림이 쪽의 2% 미만인 '글 쪽'만의 글자 점수(그림 속 글자 영향 없이 보기 위해)
           "text_pages": sum(p["image_area"] < 0.02 for p in per),
           "text_1mCER_text_pages": mean([p["text"] for p in per if p["image_area"] < 0.02]),
           "figures": sum(p["figures"] for p in per), "pred_figures": sum(p["pred_figures"] for p in per)}
    json.dump({"agg": agg, "pages": per}, open(pdir / "_score.json", "w"), ensure_ascii=False, indent=1)
    print(json.dumps(agg, ensure_ascii=False, indent=1))


def main() -> None:
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    b = sp.add_parser("build-gt"); b.add_argument("--n", type=int, default=50)
    b.add_argument("--ds", help="데이터셋 폴더(dataset.py 출력). 주면 그 분할을 평가 세트로 쓴다")
    b.add_argument("--split", default="test")
    r = sp.add_parser("run"); r.add_argument("--model", required=True); r.add_argument("--host", default="http://localhost:11434")
    r.add_argument("--think", action="store_true")
    s = sp.add_parser("score"); s.add_argument("--model", required=True)
    for x in (r, s):
        x.add_argument("--tag", default="", help="같은 모델의 다른 실행(프롬프트 등)을 pred/<model>__<tag> 에 따로 둔다")
    a = ap.parse_args()
    if a.cmd == "build-gt": build_gt_from_ds(Path(a.ds), a.split) if a.ds else build_gt(a.n)
    elif a.cmd == "run": run(a.model, a.host, a.think, a.tag)
    else: score(a.model, a.tag)


if __name__ == "__main__":
    main()
