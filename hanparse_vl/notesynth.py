"""가로줄을 친 정리 노트 모양의 쪽 합성 데이터 만들기.

  uv run python -m hanparse_vl.notesynth [--out data/notes] [--ds data/ds_mois data/ds_asm] [--train 600] [--val 30]

- E-020 은 줄마다 가로줄을 친 2단 정리 노트(제목·번호 항목·글머리표·형광 강조)를 표로 읽다가 같은 칸을 되풀이하며
  멈췄다(공개 벤치마크 실문서 분야). 학습 데이터에는 줄 친 글 쪽이 없다. 그래서 줄 친 노트 모양을 흉내 낸 쪽을 만들고
  글을 읽는 순서대로 정답을 붙인다(표가 아니라 글).
- 글은 보도자료(data/ds_mois)와 국회 회의록(data/ds_asm) 문단에서 고른다. 원래 문서 분할을 따라 학습 쪽은 train,
  검증 쪽은 val 글만 쓴다(평가용 test 는 쓰지 않는다). 실제 강의 노트·교재의 글은 쓰지 않는다.
- 모양: 1190×1684 세로 쪽, 1단(30%) 또는 2단(70%). 줄 간격마다 옅은 가로줄을 단 폭으로 긋고, 글이 끝난 뒤에도 단 아래까지
  빈 줄을 긋는다. 항목은 큰 제목("1. …"), 작은 제목("(1) …", 네모 번호), 번호 항목("① 낱말: …"), 글머리표("• …", "- …",
  "→ …")이고, 제목은 파랑·굵게, 낱말 몇 개는 옅은 형광 바탕으로 강조한다. 긴 항목은 단 폭에서 줄을 바꿔 들여 쓴다.
- 정답(지시문 v4 형식): 왼쪽 단 위→아래, 이어서 오른쪽 단. 항목 하나가 문단 하나(빈 줄로 나눔)이고, 줄 바꿈으로 나뉜
  항목은 한 문단으로 잇는다. 글머리표·번호는 글자 그대로 둔다. 가로줄·강조는 정답에 없다.
- 정답이 5,500자를 넘으면 그 쪽은 버리고 다시 뽑는다. 쪽 id 해시 시드라 다시 만들어도 같다.
- 출력: <out>/{train,val}.jsonl(sft.py --extra 형식), <out>/img/<id>.png, <out>/stats.json
"""
from __future__ import annotations

import argparse, hashlib, json, random, re
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

from .examsynth import OK_CHARS, clause, source_pool
from .handwriting import wrap
from .tablesynth import usable_fonts

PAGE = (1190, 1684)
MAX_MD = 5500
CIRCLED = "①②③④⑤⑥"
BULLETS = ["•", "-", "→", "·"]
NEED_GLYPHS = CIRCLED + "•→·※"
INK = [(20, 20, 20), (35, 35, 40), (0, 0, 0)]
HEAD_INK = [(30, 90, 200), (20, 70, 170), (0, 0, 0), (40, 40, 40)]
RULE = [(205, 205, 205), (215, 215, 215), (190, 205, 225), (225, 225, 225)]
MARK = [(255, 214, 220), (255, 240, 160), (210, 235, 255)]
BOX_NUM = "□"


def _has_glyphs(path: str, size: int = 22) -> bool:
    try:
        f = ImageFont.truetype(path, size)
    except OSError:
        return False
    tofu = bytes(f.getmask("\U0010fffd"))
    return all(f.getmask(ch).getbbox() is not None and bytes(f.getmask(ch)) != tofu for ch in NEED_GLYPHS)


_FONTS: list[str] | None = None


def note_fonts() -> list[str]:
    global _FONTS
    if _FONTS is None:
        _FONTS = [p for p in usable_fonts() if _has_glyphs(p)]
    return _FONTS


def bold_of(path: str) -> str:
    """같은 글꼴의 굵은 판이 있으면 그 경로."""
    p = Path(path)
    for cand in (p.with_name(p.stem + "Bold" + p.suffix), p.with_name(p.stem.replace("Regular", "Bold") + p.suffix),
                 p.with_name(p.stem.replace("R", "B") + p.suffix) if p.stem.endswith("R") else None):
        if cand and cand.exists() and str(cand) != path:
            return str(cand)
    return path


def heading_text(rng: random.Random, pool: list[str]) -> str | None:
    return clause(rng, pool, 4, 18)


def items_for_section(rng: random.Random, pool: list[str], sec_no: int) -> list[tuple[str, str]]:
    """(종류, 글) 목록. 종류: H 큰 제목, h 작은 제목, n 번호 항목, b 글머리표."""
    out = []
    h = heading_text(rng, pool)
    if not h:
        return out
    out.append(("H", f"{sec_no}. {h}"))
    for si in range(rng.randint(1, 3)):
        if rng.random() < 0.7:
            sh = heading_text(rng, pool)
            if sh:
                style = rng.choice(["paren", "box"])
                out.append(("h", f"({si + 1}) {sh}" if style == "paren" else f"{BOX_NUM}{si + 1} {sh}"))
        use_num = rng.random() < 0.45
        bullet = rng.choice(BULLETS)
        for k in range(rng.randint(2, 6)):
            c = clause(rng, pool, 15, 90)
            if not c:
                continue
            if use_num and k < len(CIRCLED):
                key = clause(rng, pool, 2, 8)
                out.append(("n", f"{CIRCLED[k]} {key}: {c}" if key else f"{CIRCLED[k]} {c}"))
            else:
                out.append(("b", f"{bullet} {c}"))
    return out


def build_page(pool: list[str], rng: random.Random) -> tuple[Image.Image, dict] | None:
    fonts = note_fonts()
    if not fonts:
        raise SystemExit("글꼴을 찾지 못했다(①·•·→ 를 그리는 한글 글꼴)")
    W, H = PAGE
    fpath = rng.choice(fonts)
    size = rng.randint(15, 21)
    font = ImageFont.truetype(fpath, size)
    hfont = ImageFont.truetype(bold_of(fpath), size + rng.randint(1, 5))
    pitch = round(size * rng.uniform(1.55, 1.9))
    two = rng.random() < 0.7
    mx, gap = rng.randint(60, 110), rng.randint(20, 40)
    cw = (W - 2 * mx - gap) // 2 if two else W - 2 * mx
    top, bottom = rng.randint(90, 160), H - rng.randint(70, 130)
    ink, hink, rule, mark = rng.choice(INK), rng.choice(HEAD_INK), rng.choice(RULE), rng.choice(MARK)
    im = Image.new("RGB", (W, H), (255, 255, 255))
    dr = ImageDraw.Draw(im)
    cols = 2 if two else 1
    ci, y = 0, top
    labels: list[str] = []
    placed = 0
    sec = rng.randint(1, 4)
    full = False
    while not full:
        items = items_for_section(rng, pool, sec)
        sec += 1
        if not items:
            continue
        for kind, text in items:
            f = hfont if kind in "Hh" else font
            indent = 0 if kind in "H" else (12 if kind == "h" else 22)
            hang = f.getlength(text.split(" ", 1)[0] + " ") if kind in "nb" else 0
            lines = wrap(text, f, cw - indent - 6, 1.0)
            if len(lines) > 1:  # 둘째 줄부터는 글머리 폭만큼 들여 쓴다
                rest = text[len(lines[0]):].strip()
                lines = [lines[0]] + wrap(rest, font, cw - indent - hang - 6, 1.0)
            need = len(lines) * pitch + (pitch if kind == "H" and placed else 0)
            if y + need > bottom:
                if ci + 1 < cols:
                    ci, y = ci + 1, top
                else:
                    full = True
                    break
            if kind == "H" and placed and y != top:
                y += pitch  # 큰 제목 앞 빈 줄
            x0 = mx + ci * (cw + gap)
            for li, ln in enumerate(lines):
                x = x0 + indent + (hang if li else 0)
                if kind not in "Hh" and rng.random() < 0.12:  # 낱말 하나를 형광 바탕으로
                    words = ln.split(" ")
                    wi = rng.randrange(len(words))
                    if len(words[wi]) >= 2:
                        pre = " ".join(words[:wi]) + (" " if wi else "")
                        wx = x + font.getlength(pre)
                        dr.rectangle([wx - 1, y + 1, wx + font.getlength(words[wi]) + 1, y + size + 3], fill=mark)
                dr.text((x, y), ln, font=f, fill=hink if kind in "Hh" else ink)
                y += pitch
            labels.append(" ".join(text.split()))
            placed += 1
        if placed > 80:
            break
    if placed < 6:
        return None
    for c in range(cols):  # 가로줄: 단 폭으로 줄 간격마다, 단 아래까지
        x0 = mx + c * (cw + gap)
        yy = top + size + max(4, (pitch - size) // 2)
        while yy < bottom + pitch:
            dr.line([(x0, yy), (x0 + cw, yy)], fill=rule, width=1)
            yy += pitch
    md = "\n\n".join(labels)
    meta = {"font": Path(fpath).name, "size": size, "two_col": two, "items": placed}
    return im, {"md": md, "meta": meta}


def make_page(pid: str, img_dir: Path, pool: list[str]) -> dict | None:
    rng = random.Random(int(hashlib.sha1(pid.encode()).hexdigest(), 16))
    for _ in range(100):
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
    ap.add_argument("--out", default="data/notes")
    ap.add_argument("--ds", nargs="*", default=["data/ds_mois", "data/ds_asm"])
    ap.add_argument("--train", type=int, default=600)
    ap.add_argument("--val", type=int, default=30)
    a = ap.parse_args()
    out = Path(a.out)
    (out / "img").mkdir(parents=True, exist_ok=True)
    stats: dict = {"fonts": [Path(f).name for f in note_fonts()]}
    for split, n in (("train", a.train), ("val", a.val)):
        pool = [t for t in source_pool([Path(d) for d in a.ds], split) if OK_CHARS.fullmatch(t)]
        if len(pool) < 20:
            raise SystemExit(f"{split}: 글이 너무 적다({len(pool)}개)")
        rows = []
        for i in range(n):
            r = make_page(f"notes_{split}_{i:05d}", out / "img", pool)
            if r:
                rows.append({**r, "split": split})
        with open(out / f"{split}.jsonl", "w") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        m = [r["meta"] for r in rows]
        k = max(1, len(rows))
        stats[split] = {"pages": len(rows), "pool_paragraphs": len(pool),
                        "target_chars_mean": round(sum(len(r["target_md"]) for r in rows) / k),
                        "target_chars_max": max((len(r["target_md"]) for r in rows), default=0),
                        "two_col_share": round(sum(x["two_col"] for x in m) / k, 3),
                        "items_mean": round(sum(x["items"] for x in m) / k, 1)}
    (out / "stats.json").write_text(json.dumps(stats, ensure_ascii=False, indent=1))
    print(json.dumps(stats, ensure_ascii=False))


if __name__ == "__main__":
    main()
