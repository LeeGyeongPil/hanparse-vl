"""OFL 한국어 손글씨체로 손편지 모양 합성 데이터 만들기 (D-016).

  uv run --with fonttools python -m hanparse_vl.handwriting --fonts data/fonts [--train 600 --val 60]

- 실제 손글씨 공개 데이터는 라이선스가 맞는 것을 아직 찾지 못해, OFL 손글씨체(나눔손글씨 펜·붓, 개구, 하이멜로디,
  감자꽃, 가난한 이야기, 싱글데이, 연성, 동해독도, 독도, 귀여운)로 그린다. 글꼴 파일은 레포에 넣지 않는다
  (google/fonts 의 ofl/<이름>/ 에서 받는다).
- 글: 보도자료(data/ds)와 국회 회의록(data/ds_asm) 문단에서 고른다. 원래 문서 분할을 따라 평가 문서의 글은 학습에 쓰지 않는다.
- 모양: 연한 색 편지지 + 가장자리 도형 + 줄(실선·점선) + 가끔 인쇄체 제목, 글자마다 크기·기준선·기울기를 흔들고,
  잉크 색·흐림·잡음·JPEG 압축을 무작위로. 글꼴에 없는 글자가 있는 줄은 다른 글꼴로 바꾼다.
- 사진 모양(D-021, --photo 비율): 공개 손글씨 평가 자료에는 종이를 찍은 사진이 섞여 있어, 책상 바탕 위에 놓고 원근으로
  기울이고 조명 기울기·그림자·흰 균형을 흔든다(정답은 그대로).
- 정답: 줄마다 한 줄씩(제목이 있으면 첫 줄). 출력: <out>/{train,val}.jsonl, <out>/img/
"""
from __future__ import annotations

import argparse, hashlib, io, json, random, re
from pathlib import Path

from PIL import Image, ImageDraw, ImageFilter, ImageFont


TAG = re.compile(r"<[^>]+>")
HEADERS = ["한글 손 편지", "책 속 인물에게 보내는 편지", "감사 편지 쓰기 대회", "우리 가족에게 쓰는 편지", "선생님께 드리는 글",
           "나의 꿈 글쓰기", "독서 감상문", "마음을 전하는 손편지"]
PAPER = [(232, 244, 252), (255, 248, 230), (245, 250, 238), (252, 238, 244), (248, 248, 248), (236, 240, 255)]
INK = [(20, 20, 20), (30, 40, 120), (10, 30, 80), (70, 70, 70), (90, 90, 95), (40, 40, 40)]


def sentences(ds: Path, split: str) -> list[str]:
    """학습 정답(target_md)의 문단에서 띄어쓰기가 살아 있는 글을 고른다(표·그림·설명 블록 제외)."""
    out = []
    f = ds / f"{split}.jsonl"
    if not f.exists():
        return out
    for line in open(f):
        r = json.loads(line)
        for blk in r["target_md"].split("\n\n"):
            if blk.lstrip().startswith(("<table", "<figure", "<desc", "|")):
                continue
            t = " ".join(TAG.sub(" ", re.sub(r"^[#>\-*\s]+", "", blk)).split())
            if 12 <= len(t) <= 400 and re.search(r"[가-힣]{2}", t):
                out.append(t)
    return out


def wrap(text: str, font: ImageFont.FreeTypeFont, width: float, spacing: float) -> list[str]:
    """글자 폭 합으로 줄을 나눈다(띄어쓰기 단위, 긴 낱말은 글자 단위)."""
    lines, cur = [], ""
    for w in text.split(" "):
        cand = (cur + " " + w).strip()
        if sum(font.getlength(c) * spacing for c in cand) <= width:
            cur = cand
        else:
            if cur:
                lines.append(cur)
            cur = w
    if cur:
        lines.append(cur)
    return lines


def covers(cmap: set[int], s: str) -> bool:
    return all(ord(c) in cmap or c.isspace() for c in s)


DESK = [(120, 92, 70), (160, 130, 100), (90, 90, 95), (200, 195, 185), (60, 55, 50), (230, 225, 215)]


def _persp_coeffs(src, dst):
    """PIL PERSPECTIVE 변환 계수(출력 좌표 dst → 입력 좌표 src)."""
    import numpy as np
    A, b = [], []
    for (x, y), (u, v) in zip(dst, src):
        A += [[x, y, 1, 0, 0, 0, -u * x, -u * y], [0, 0, 0, x, y, 1, -v * x, -v * y]]
        b += [u, v]
    return np.linalg.solve(np.array(A, float), np.array(b, float)).tolist()


def photo(im: Image.Image, rng: random.Random) -> Image.Image:
    """종이를 휴대폰으로 찍은 모양: 책상 바탕 위에 놓고, 원근으로 기울이고, 조명 기울기·그림자를 준다."""
    import numpy as np
    W, H = im.size
    mw, mh = int(W * rng.uniform(0.04, 0.12)), int(H * rng.uniform(0.04, 0.12))
    CW, CH = W + 2 * mw, H + 2 * mh
    dc = rng.choice(DESK)
    desk = np.full((CH, CW, 3), dc, np.float32) + np.random.default_rng(rng.randint(0, 2**31)).normal(0, 6, (CH, CW, 1))
    canvas = Image.fromarray(np.clip(desk, 0, 255).astype("uint8"))
    canvas.paste(im, (mw, mh))
    j = lambda a: rng.uniform(-a, a)
    dst = [(mw + j(0.06 * W), mh + j(0.05 * H)), (mw + W + j(0.06 * W), mh + j(0.05 * H)),
           (mw + W + j(0.06 * W), mh + H + j(0.05 * H)), (mw + j(0.06 * W), mh + H + j(0.05 * H))]
    src = [(mw, mh), (mw + W, mh), (mw + W, mh + H), (mw, mh + H)]
    out = canvas.transform((CW, CH), Image.PERSPECTIVE, _persp_coeffs(src, dst), Image.BICUBIC, fillcolor=dc)
    a = np.asarray(out, np.float32)
    gx, gy = np.meshgrid(np.linspace(0, 1, CW), np.linspace(0, 1, CH))
    ang = rng.uniform(0, 2 * np.pi)
    light = 1 + rng.uniform(0.1, 0.3) * (np.cos(ang) * (gx - 0.5) + np.sin(ang) * (gy - 0.5))
    if rng.random() < 0.5:  # 손·폰 그림자
        cx, cy, r = rng.uniform(0, 1), rng.uniform(0, 1), rng.uniform(0.2, 0.5)
        light *= 1 - rng.uniform(0.15, 0.35) * np.exp(-(((gx - cx) ** 2 + (gy - cy) ** 2) / (r * r)))
    a = a * light[..., None] * rng.uniform(0.85, 1.0) + np.array([rng.uniform(-8, 8)] * 3)  # 흰 균형 흔들기
    return Image.fromarray(np.clip(a, 0, 255).astype("uint8"))


def render_page(lines_src: list[str], fonts: list[tuple[Path, set[int]]], sans: Path | None,
                rng: random.Random, photo_p: float = 0.0) -> tuple[Image.Image, list[str]]:
    W, H = rng.choice([(1000, 1400), (1100, 1500), (900, 1300)])
    paper = rng.choice(PAPER)
    im = Image.new("RGB", (W, H), paper)
    dr = ImageDraw.Draw(im)
    # 가장자리 장식 도형
    for _ in range(rng.randint(3, 10)):
        x, y = rng.choice([(rng.randint(0, W), rng.randint(0, H // 6)), (rng.randint(0, W), rng.randint(H * 5 // 6, H)),
                           (rng.randint(0, W // 8), rng.randint(0, H)), (rng.randint(W * 7 // 8, W), rng.randint(0, H))])
        r = rng.randint(20, 120)
        col = tuple(min(255, max(0, c + rng.randint(-60, 20))) for c in paper)
        (dr.ellipse if rng.random() < 0.6 else dr.rectangle)([x - r, y - r, x + r, y + r], fill=col)
    out_lines: list[str] = []
    top = rng.randint(90, 180)
    if sans and rng.random() < 0.6:
        t = rng.choice(HEADERS)
        if rng.random() < 0.5:
            t = f"제{rng.randint(1, 15)}회 {t}"
        hf = ImageFont.truetype(str(sans), rng.randint(34, 52))
        dr.text((rng.randint(60, 120), top - 70), t, font=hf, fill=rng.choice([(40, 80, 160), (200, 80, 60), (30, 30, 30)]))
        out_lines.append(t)
        top += 30
    fpath, cmap = rng.choice(fonts)
    size = rng.randint(34, 52)
    font = ImageFont.truetype(str(fpath), size)
    pitch = int(size * rng.uniform(1.5, 2.1))
    left, right = rng.randint(70, 130), W - rng.randint(70, 130)
    rule = rng.choice(["solid", "dashed", "none"])
    rule_col = rng.choice([(150, 180, 230), (180, 180, 180), (120, 160, 210)])
    spacing = rng.uniform(1.0, 1.25)
    ink = rng.choice(INK)
    y = top + pitch
    bottom = H - rng.randint(150, 260)
    while y < bottom:
        if rule != "none":
            for x in range(left - 20, right + 20, 14 if rule == "dashed" else 1):
                dr.line([(x, y + 6), (x + (7 if rule == "dashed" else 1), y + 6)], fill=rule_col, width=2)
        y += pitch
    # 글 쓰기
    y = top + pitch
    text = " ".join(rng.sample(lines_src, min(len(lines_src), rng.randint(2, 6))))
    for ln in wrap(text, font, right - left, spacing):
        if y >= bottom:
            break
        f, cm = font, cmap
        if not covers(cm, ln):
            alt = [(p, c) for p, c in fonts if covers(c, ln)]
            if not alt:
                continue
            p, cm = rng.choice(alt); f = ImageFont.truetype(str(p), size)
        x = left + rng.randint(-10, 25)
        for ch in ln:
            if ch == " ":
                x += f.getlength(" ") * rng.uniform(1.0, 2.2)
                continue
            s = max(10, int(size * rng.uniform(0.9, 1.1)))
            ff = f if s == size else ImageFont.truetype(f.path, s)
            glyph = Image.new("L", (s * 2, s * 2), 0)
            ImageDraw.Draw(glyph).text((s // 2, s // 2), ch, font=ff, fill=255)
            glyph = glyph.rotate(rng.uniform(-6, 6), resample=Image.BICUBIC)
            im.paste(Image.new("RGB", glyph.size, ink), (int(x - s // 2), int(y - s - s // 2 + rng.randint(-3, 3))), glyph)
            x += ff.getlength(ch) * spacing * rng.uniform(0.95, 1.08)
        out_lines.append(ln)
        y += pitch
    im = im.rotate(rng.uniform(-1.5, 1.5), resample=Image.BICUBIC, fillcolor=paper)
    if rng.random() < photo_p:
        im = photo(im, rng); W, H = im.size
    if rng.random() < 0.7:
        im = im.filter(ImageFilter.GaussianBlur(rng.uniform(0.2, 0.9)))
    w = rng.choice([640, 800, 1000, W])
    im = im.resize((w, int(H * w / W)), Image.LANCZOS)
    buf = io.BytesIO(); im.save(buf, "JPEG", quality=rng.randint(55, 92)); buf.seek(0)
    return Image.open(buf).convert("RGB"), out_lines


def main() -> None:
    from fontTools.ttLib import TTFont

    ap = argparse.ArgumentParser()
    ap.add_argument("--fonts", default="data/fonts", help="OFL 손글씨체 .ttf 폴더")
    ap.add_argument("--sans", default="", help="인쇄체 제목용 글꼴(.ttf/.otf, 없으면 제목 없음)")
    ap.add_argument("--ds", nargs="*", default=["data/ds", "data/ds_asm"])
    ap.add_argument("--out", default="data/hw")
    ap.add_argument("--train", type=int, default=600)
    ap.add_argument("--val", type=int, default=60)
    ap.add_argument("--photo", type=float, default=0.5, help="휴대폰 사진 모양(책상·원근·조명)으로 만들 비율")
    a = ap.parse_args()
    fonts = []
    for p in sorted(Path(a.fonts).glob("*.ttf")):
        cm = TTFont(str(p), lazy=True).getBestCmap()
        fonts.append((p, set(cm)))
    out = Path(a.out); (out / "img").mkdir(parents=True, exist_ok=True)
    sans = Path(a.sans) if a.sans else None
    for split, n in (("train", a.train), ("val", a.val)):
        src = [t for d in a.ds for t in sentences(Path(d), split)]
        with open(out / f"{split}.jsonl", "w") as f:
            for i in range(n):
                pid = f"hw_{split}_{i:05d}"
                rng = random.Random(int(hashlib.sha1(pid.encode()).hexdigest(), 16))
                im, lines = render_page(src, fonts, sans, rng, a.photo)
                im.save(out / "img" / f"{pid}.jpg", quality=95)
                im.close()
                text = "\n".join(lines)
                f.write(json.dumps({"id": pid, "doc": pid, "page": 1, "split": split, "image": f"img/{pid}.jpg",
                                    "image_area": 0.0, "target_md": text,
                                    "elements": [{"type": "para", "text": text.replace("\n", " ")}]},
                                   ensure_ascii=False) + "\n")
        print(f"{split}: {n} pages from {len(src)} sentences")


if __name__ == "__main__":
    main()
