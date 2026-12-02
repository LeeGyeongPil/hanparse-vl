"""시험지 모양의 2단 문제 쪽 합성 데이터 만들기 (D-0xx).

  uv run python -m hanparse_vl.examsynth [--out data/exam2] [--train 800] [--val 40]

- 미세조정 뒤 2단 시험지·문서 사진에서 읽기 순서가 나빠졌다(벤치마크 시험지 조각 0.95 → 0.90). 학습 데이터의 2단은
  국회 회의록뿐이라 시험지 배치(번호 문항, 선택지 ①~⑤, 보기 상자, 지문 상자)가 없다. 그래서 문항 형식만 흉내 낸
  쪽을 만들고 읽는 순서를 정확한 정답으로 붙인다.
- 실제 시험지의 글·제목·로고·기관 이름은 쓰지 않는다. 머리글은 "모의 평가 문제지 · 1교시", "연습 문제 (2)" 같은 중립 제목에
  무작위 숫자를 붙인다. 지문·문항·선택지의 글은 보도자료(data/ds)와 국회 회의록(data/ds_asm) 문단에서 고른다.
  원래 문서 분할을 따라 학습 쪽은 train, 검증 쪽은 val 글만 쓴다(평가용 test 는 쓰지 않는다).
- 모양: 1190×1684 세로 쪽, 머리글 줄(제목 + 쪽 번호 "2/8" 또는 아래쪽 "- 3 -"), 가운데 세로선으로 나뉜 2단.
  왼쪽 단을 위에서 아래로 채우고 이어서 오른쪽 단. 가끔 맨 위에 두 단을 가로지르는 지문 상자가 먼저 온다.
  문항은 "N. 질문", 가끔 〈보기〉 상자(ㄱ. ㄴ. ㄷ.), 선택지 ①~⑤(한 줄에 1·2·3개씩). 문항은 한 단 안에서 쪼개지 않는다.
- 정답(지시문 v4 형식): 머리글·쪽 번호는 학습 정답 어디에도 없어 뺀다(ds·ds_asm 정답에서 쪽 번호 문단 0건 확인).
  가로지르는 지문 → 왼쪽 단 → 오른쪽 단 순서. 문단은 빈 줄로 나누고, 선택지는 한 줄에 하나씩 "① …"(이미지에서 한 줄에
  둘·셋씩 있어도 쓰는 순서는 같다). 〈보기〉는 상자의 줄을 그대로 쓴다(표 아님). ①~⑤ 는 문자 그대로 둔다.
- 정답이 5,500자를 넘거나 그림이 쪽에 안 들어가면 그 쪽은 버리고 다시 뽑는다. 쪽 id 해시 시드라 다시 만들어도 같다.
- 출력: <out>/{train,val}.jsonl(sft.py --extra 형식), <out>/img/<id>.png, <out>/stats.json
"""
from __future__ import annotations

import argparse, hashlib, json, random, re
from dataclasses import dataclass, field
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

from .handwriting import sentences, wrap
from .tablesynth import usable_fonts

PAGE = (1190, 1684)
MAX_MD = 5500
CIRCLED = "①②③④⑤"
KIYEOK = ["ㄱ", "ㄴ", "ㄷ", "ㄹ"]
BOX_L, BOX_R = "〈", "〉"
NEED_GLYPHS = CIRCLED + "ㄱㄴㄷㄹ" + BOX_L + BOX_R + "[]~·"
# 글꼴에 없는 글자(한자·특수 기호)가 섞인 글은 쓰지 않는다. 실제 시험·기관을 떠올리게 하는 낱말도 뺀다.
OK_CHARS = re.compile(r"[가-힣0-9A-Za-z ,.()·%~\-'\"?!:;“”‘’…]+")
BANNED_SRC = re.compile(r"수능|대학수학능력|평가원|교육과정평가원|EBS|모의고사|수험")

TITLES = ["모의 평가 문제지 · {k}교시", "연습 문제 ({k})", "실전 대비 문제 {k}회", "단원 확인 평가 {k}", "종합 연습 문제지 · {k}회"]
GROUP_HEAD = ["[{a}~{b}] 다음 글을 읽고 물음에 답하시오.", "[{a}~{b}] 다음 글을 읽고 질문에 답하시오.",
              "※ [{a}~{b}] 다음 글을 잘 읽고 물음에 답하시오."]
STEMS = ["윗글에 대한 설명으로 가장 적절한 것은?", "윗글의 내용과 일치하는 것은?", "윗글에서 알 수 있는 내용으로 적절하지 않은 것은?",
         "윗글의 내용으로 보아 옳은 것은?", "윗글을 바탕으로 추론한 내용으로 가장 적절한 것은?",
         "다음 글의 중심 내용으로 가장 적절한 것은?",
         "다음 중 위 내용과 가장 가까운 것은?", "윗글에 나타난 서술상의 특징으로 가장 적절한 것은?",
         "윗글의 흐름을 고려할 때 알맞은 것은?", "이 글에서 설명하는 내용으로 옳지 않은 것은?"]
STEMS_BOX = ["〈보기〉를 참고하여 윗글을 이해한 것으로 적절한 것은?", "〈보기〉의 내용과 일치하는 것은?",
             "〈보기〉에 비추어 윗글을 설명한 것으로 가장 적절한 것은?"]
STEMS_NOPASSAGE = ["다음 글에 대한 설명으로 가장 적절한 것은?", "다음 내용과 일치하는 것은?", "다음 글을 읽고 알 수 있는 것은?",
                   "아래 글의 내용으로 적절하지 않은 것은?"]
INK = [(15, 15, 15), (30, 30, 30), (0, 0, 0), (45, 45, 50)]
PAPER = [(255, 255, 255), (252, 252, 250), (250, 250, 246)]
MODE_W = [("one", 0.6), ("two", 0.25), ("three", 0.15)]
PER_LINE = {"one": 1, "two": 2, "three": 3}


# ---------------- 글 고르기 ----------------
def source_pool(ds: list[Path], split: str) -> list[str]:
    """split 의 정답 문단 중 시험 문항에 쓸 만한 문장 글: 글꼴에 있는 글자만, 15~300자, 한글 위주."""
    out, seen = [], set()
    for d in ds:
        for t in sentences(Path(d), split):
            if not 15 <= len(t) <= 300 or t in seen or BANNED_SRC.search(t) or not OK_CHARS.fullmatch(t):
                continue
            if sum("가" <= c <= "힣" for c in t) < 0.5 * len(t):
                continue
            seen.add(t)
            out.append(t)
    return out


def clause(rng: random.Random, pool: list[str], lo: int, hi: int) -> str | None:
    """문단에서 낱말 단위로 lo~hi 자 구절을 잘라 선택지 글로 쓴다(끝의 문장부호는 뗀다)."""
    for _ in range(12):
        words = rng.choice(pool).split()
        i = rng.randrange(len(words))
        cur = ""
        for w in words[i:]:
            nxt = (cur + " " + w).strip()
            if len(nxt) > hi:
                break
            cur = nxt
            if len(cur) >= lo and rng.random() < 0.35:
                break
        cur = cur.strip(" ,.;:?!").strip()
        if lo <= len(cur) <= hi and re.search(r"[가-힣]{2}", cur):
            return cur
    return None


def passage(rng: random.Random, pool: list[str], n: int) -> list[str]:
    """지문 문단 n개(각 문단은 문단 하나 또는 두 문장 이어 붙임)."""
    out = []
    for _ in range(n):
        t = rng.choice(pool)
        if len(t) < 120 and rng.random() < 0.5:
            t = t + " " + rng.choice(pool)
        out.append(t[:360].rsplit(" ", 1)[0] if len(t) > 360 else t)
    return out


# ---------------- 글꼴 ----------------
def _has_glyphs(path: str, size: int = 22) -> bool:
    """선택지 번호·보기 기호가 글꼴에 있는가(없는 글자는 같은 빈칸 모양으로 그려진다)."""
    try:
        f = ImageFont.truetype(path, size)
    except OSError:
        return False
    tofu = bytes(f.getmask("\U0010fffd"))
    for ch in NEED_GLYPHS:
        m = f.getmask(ch)
        if m.getbbox() is None or bytes(m) == tofu:
            return False
    return True


_EXAM_FONTS: list[str] | None = None


def exam_fonts() -> list[str]:
    global _EXAM_FONTS
    if _EXAM_FONTS is None:
        _EXAM_FONTS = [p for p in usable_fonts() if _has_glyphs(p)]
    return _EXAM_FONTS


def is_serif(path: str) -> bool:
    return any(k in Path(path).name.lower() for k in ("myungjo", "myeongjo", "serif", "batang"))


# ---------------- 조각(unit): 한 단 안에서 쪼개지 않는 덩어리 ----------------
@dataclass
class Unit:
    h: float = 0.0
    ops: list = field(default_factory=list)   # ("t", x, y, 글) / ("r", x0, y0, x1, y1)
    label: str = ""
    kind: str = "q"                           # q 문항 / p 지문 묶음 머리


class Ctx:
    """한 쪽에서 쓰는 글꼴·크기·줄 간격과 글 모음."""

    def __init__(self, font_path: str, size: int, pitch: float, pool: list[str], rng: random.Random):
        self.font = ImageFont.truetype(font_path, size)
        self.size, self.pitch, self.pool, self.rng = size, pitch, pool, rng

    def lines(self, text: str, width: float) -> list[str]:
        return wrap(text, self.font, width, 1.0)


def wrapped_hang(ctx: Ctx, text: str, width: float, indent_of: str) -> list[tuple[float, str]]:
    """첫 줄은 그대로, 다음 줄은 indent_of 폭만큼 들여 쓴 (x 간격, 글) 목록."""
    ind = ctx.font.getlength(indent_of)
    first = ctx.lines(text, width)
    if not first:
        return []
    # 들여쓰기 때문에 줄이 길어지지 않게 첫 줄 뒤는 좁은 폭으로 다시 감는다
    head = first[0]
    rest = text[len(head):].strip()
    out = [(0.0, head)]
    if rest:
        out += [(ind, ln) for ln in ctx.lines(rest, width - ind)]
    return out


def question_unit(ctx: Ctx, n: int, width: float, has_passage: bool) -> Unit | None:
    rng, pool = ctx.rng, ctx.pool
    u = Unit(kind="q")
    y = 0.0
    stem = rng.choice(STEMS if has_passage else STEMS_NOPASSAGE)
    lead = ""
    if not has_passage and rng.random() < 0.7:  # 지문 없는 문항은 문장 하나를 앞에 붙인다
        lead = rng.choice([t for t in pool if len(t) <= 110] or pool)[:110] + " "
    use_box = rng.random() < 0.28
    if use_box:
        stem = rng.choice(STEMS_BOX)
    text = f"{n}. {lead}{stem}"
    for dx, ln in wrapped_hang(ctx, text, width, f"{n}. "):
        u.ops.append(("t", dx, y, ln))
        y += ctx.pitch
    y += ctx.pitch * 0.2
    sections = [text]
    if use_box:  # 〈보기〉 상자
        pad = 10
        items = []
        k = rng.randint(2, 4)
        for i in range(k):
            c = clause(rng, pool, 14, 60)
            if not c:
                return None
            items.append(f"{KIYEOK[i]}. {c}")
        inner = [BOX_L + "보기" + BOX_R]
        box_ops, by = [], pad
        tw = ctx.font.getlength(inner[0])
        box_ops.append(("t", (width - 2 * pad - tw) / 2 + pad, by, inner[0]))
        by += ctx.pitch
        for it in items:
            for dx, ln in wrapped_hang(ctx, it, width - 2 * pad, "ㄱ. "):
                box_ops.append(("t", pad + dx, by, ln))
                by += ctx.pitch
        by += pad - ctx.pitch * 0.1
        u.ops.append(("r", 0, y, width, y + by))
        u.ops += [(o[0], o[1], o[2] + y, o[3]) if o[0] == "t" else o for o in box_ops]
        y += by + ctx.pitch * 0.35
        sections.append("\n".join(items))
    # 선택지
    mode = rng.choices([m for m, _ in MODE_W], [w for _, w in MODE_W])[0]
    lo, hi = {"one": (8, 40), "two": (8, 18), "three": (8, 12)}[mode]
    ch = []
    for _ in range(5):
        c = clause(rng, pool, lo, hi)
        if not c:
            return None
        ch.append(c)
    entries = [f"{CIRCLED[i]} {c}" for i, c in enumerate(ch)]
    per = PER_LINE[mode]
    while per > 1 and max(ctx.font.getlength(e) for e in entries) > width / per - 14:
        per -= 1
    if per == 1:
        for e in entries:
            for dx, ln in wrapped_hang(ctx, e, width, "① "):
                u.ops.append(("t", dx + 6, y, ln))
                y += ctx.pitch
    else:
        for i in range(0, 5, per):
            for j, e in enumerate(entries[i:i + per]):
                u.ops.append(("t", 6 + j * width / per, y, e))
            y += ctx.pitch
    sections.append("\n".join(entries))
    u.h = y
    u.label = "\n\n".join(sections)
    return u


def passage_unit(ctx: Ctx, a: int, b: int, width: float, n_para: int, boxed: bool) -> Unit:
    """"[a~b] 다음 글을 읽고…" 줄 + 지문 문단(상자 또는 맨살)."""
    rng = ctx.rng
    u = Unit(kind="p")
    head = rng.choice(GROUP_HEAD).format(a=a, b=b)
    y = 0.0
    for dx, ln in wrapped_hang(ctx, head, width, ""):
        u.ops.append(("t", dx, y, ln))
        y += ctx.pitch
    y += ctx.pitch * 0.25
    paras = passage(rng, ctx.pool, n_para)
    pad = 12 if boxed else 0
    top = y
    y += pad
    for t in paras:
        for ln in ctx.lines(t, width - 2 * pad):
            u.ops.append(("t", pad, y, ln))
            y += ctx.pitch
        y += ctx.pitch * 0.4
    y += pad - ctx.pitch * 0.4
    if boxed:
        u.ops.append(("r", 0, top, width, y))
    u.h = y + ctx.pitch * 0.2
    u.label = "\n\n".join([head] + paras)
    return u


# ---------------- 쪽 ----------------
def build_page(pool: list[str], rng: random.Random) -> tuple[Image.Image, dict] | None:
    fonts = exam_fonts()
    if not fonts:
        raise SystemExit("글꼴을 찾지 못했다(①~⑤·〈〉 를 그리는 한글 글꼴)")
    W, H = PAGE
    fpath = rng.choice(fonts)
    size = rng.randint(18, 25)
    ctx = Ctx(fpath, size, size * rng.uniform(1.35, 1.7), pool, rng)
    mx, gap = rng.randint(55, 95), rng.randint(40, 70)
    cw = (W - 2 * mx - gap) // 2
    paper, ink = rng.choice(PAPER), rng.choice(INK)
    im = Image.new("RGB", (W, H), paper)
    dr = ImageDraw.Draw(im)
    hf = ImageFont.truetype(fpath, rng.randint(20, 28))
    # 머리글: 정답에 쓰지 않는다
    title = rng.choice(TITLES).format(k=rng.randint(1, 6))
    tot = rng.randint(2, 12)
    pg = rng.randint(1, tot)
    pnum = rng.choice([f"{pg}/{tot}", f"- {pg} -", f"{pg}"])
    foot = rng.random() < 0.4
    hy = rng.randint(40, 62)
    dr.text((mx, hy), title, font=hf, fill=ink)
    if not foot:
        dr.text((W - mx - hf.getlength(pnum), hy), pnum, font=hf, fill=ink)
    else:
        dr.text(((W - hf.getlength(pnum)) / 2, H - rng.randint(55, 80)), pnum, font=hf, fill=ink)
    ry = hy + hf.size + 14
    dr.line([(mx, ry), (W - mx, ry)], fill=ink, width=rng.choice([1, 2, 3]))
    top = ry + rng.randint(26, 44)
    bottom = H - (rng.randint(110, 150) if foot else rng.randint(60, 100))
    qn = rng.randint(1, 30)
    full_label = ""
    y0 = top
    full_ops = None
    if rng.random() < 0.3:  # 두 단을 가로지르는 지문
        k = rng.randint(2, 4)
        fu = passage_unit(ctx, qn, qn + k - 1, W - 2 * mx, rng.randint(2, 4), rng.random() < 0.7)
        if top + fu.h > bottom - 300:
            return None
        full_ops, full_label = fu, fu.label
        y0 = top + fu.h + rng.randint(20, 36)
        pend = k
    else:
        pend = 0
    rule = rng.choice([1, 1, 2])
    cols: list[list[Unit]] = [[], []]
    col_y = [[y0], [y0]]
    ci, cy = 0, y0
    max_q = rng.randint(8, 16) if rng.random() < 0.85 else rng.randint(3, 7)
    groups = [[full_ops, qn, 0]] if full_ops is not None else []  # [머리 조각, 첫 문항 번호, 놓인 문항 수]
    nq, spacing = 0, ctx.pitch * rng.uniform(0.7, 1.3)
    has_pass = full_ops is not None
    fail = 0
    while nq < max_q:
        if pend == 0 and rng.random() < 0.35:
            k = rng.randint(1, 3)
            u = passage_unit(ctx, qn, qn + k - 1, cw, rng.randint(1, 2), rng.random() < 0.6)
            kind, pend_new = "p", k
        else:
            u, kind, pend_new = question_unit(ctx, qn, cw, has_pass or pend > 0), "q", 0
        if u is None:
            fail += 1
            if fail > 20:
                return None
            continue
        if cy + u.h > bottom:
            if ci == 1:
                break
            ci, cy = 1, y0
            if cy + u.h > bottom:
                break
        u_x = mx + ci * (cw + gap)
        cols[ci].append((u, u_x, cy))
        cy += u.h + spacing
        if kind == "p":
            pend, has_pass = pend_new, True
            groups.append([u, qn, 0])
        else:
            if groups:
                groups[-1][2] += 1
            qn += 1
            nq += 1
            pend = max(0, pend - 1)
            if pend == 0 and full_ops is None:
                has_pass = False
    # 끝에 문항 없이 남은 지문 묶음은 뺀다
    for c in (1, 0):
        if cols[c] and cols[c][-1][0].kind == "p":
            gone = cols[c].pop()[0]
            groups[:] = [g for g in groups if g[0] is not gone]
            break
    if nq < 3:
        return None
    for gu, first, cnt in groups:  # 실제로 놓인 문항 수에 맞춰 "[a~b]" 를 고친다
        if cnt == 0:  # 아래 문항이 하나도 없는 가로 지문
            return None
        fix = f"[{first}~{first + cnt - 1}]" if cnt > 1 else f"[{first}]"
        gu.ops[0] = ("t", gu.ops[0][1], gu.ops[0][2], re.sub(r"\[\d+(?:~\d+)?\]", fix, gu.ops[0][3], count=1))
        gu.label = re.sub(r"\[\d+(?:~\d+)?\]", fix, gu.label, count=1)
    full_label = full_ops.label if full_ops is not None else ""
    # 그리기
    if full_ops is not None:
        _draw(dr, full_ops, mx, top, ctx, ink, rule)
    vx = mx + cw + gap / 2
    dr.line([(vx, y0 - 8), (vx, bottom)], fill=ink, width=rule)
    for c in cols:
        for u, x, y in c:
            _draw(dr, u, x, y, ctx, ink, rule)
    blocks = ([full_label] if full_label else []) + [u.label for c in cols for u, _, _ in c]
    md = "\n\n".join(blocks)
    meta = {"font": Path(fpath).name, "size": size, "full_passage": full_ops is not None, "questions": nq,
            "multi_choice_lines": any(_multi(u) for c in cols for u, _, _ in c)}
    return im, {"md": md, "meta": meta}


def _multi(u: Unit) -> bool:
    """한 줄에 선택지가 둘 이상인 문항인가(같은 y 에 ①~⑤ 글이 둘 이상)."""
    ys: dict[float, int] = {}
    for o in u.ops:
        if o[0] == "t" and o[3][:1] in CIRCLED:
            ys[o[2]] = ys.get(o[2], 0) + 1
    return any(v > 1 for v in ys.values())


def _draw(dr: ImageDraw.ImageDraw, u: Unit, x: float, y: float, ctx: Ctx, ink, rule: int) -> None:
    for o in u.ops:
        if o[0] == "t":
            dr.text((x + o[1], y + o[2]), o[3], font=ctx.font, fill=ink)
        else:
            dr.rectangle([x + o[1], y + o[2], x + o[3], y + o[4]], outline=ink, width=rule)


def make_page(pid: str, img_dir: Path, pool: list[str]) -> dict | None:
    rng = random.Random(int(hashlib.sha1(pid.encode()).hexdigest(), 16))
    for _ in range(200):
        r = build_page(pool, rng)
        if r is None or not 0 < len(r[1]["md"]) <= MAX_MD:
            continue
        im, d = r
        im.save(img_dir / f"{pid}.png")
        md = d["md"]
        return {"id": pid, "doc": pid, "page": 1, "image": f"img/{pid}.png", "image_area": 0.0, "target_md": md,
                "elements": [{"type": "para", "text": " ".join(md.split())}], "meta": d["meta"]}
    return None


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/exam2")
    ap.add_argument("--ds", nargs="*", default=["data/ds", "data/ds_asm"])
    ap.add_argument("--train", type=int, default=800)
    ap.add_argument("--val", type=int, default=40)
    a = ap.parse_args()
    out = Path(a.out)
    (out / "img").mkdir(parents=True, exist_ok=True)
    stats: dict = {"fonts": [Path(f).name for f in exam_fonts()]}
    for split, n in (("train", a.train), ("val", a.val)):
        pool = source_pool([Path(d) for d in a.ds], split)
        if len(pool) < 20:
            raise SystemExit(f"{split}: 글이 너무 적다({len(pool)}개)")
        rows = []
        for i in range(n):
            r = make_page(f"exam2_{split}_{i:05d}", out / "img", pool)
            if r:
                rows.append({**r, "split": split})
        with open(out / f"{split}.jsonl", "w") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        m = [r["meta"] for r in rows]
        used: dict[str, int] = {}
        for x in m:
            used[x["font"]] = used.get(x["font"], 0) + 1
        k = max(1, len(rows))
        stats[split] = {"pages": len(rows), "pool_paragraphs": len(pool),
                        "target_chars_mean": round(sum(len(r["target_md"]) for r in rows) / k),
                        "target_chars_max": max((len(r["target_md"]) for r in rows), default=0),
                        "full_passage_share": round(sum(x["full_passage"] for x in m) / k, 3),
                        "multi_choice_lines_share": round(sum(x["multi_choice_lines"] for x in m) / k, 3),
                        "questions_mean": round(sum(x["questions"] for x in m) / k, 1), "fonts_used": used}
    (out / "stats.json").write_text(json.dumps(stats, ensure_ascii=False, indent=1))
    print(json.dumps(stats, ensure_ascii=False))


if __name__ == "__main__":
    main()
