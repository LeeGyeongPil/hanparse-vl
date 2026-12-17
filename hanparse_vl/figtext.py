"""그림 영역 속 글자를 macOS 내장 OCR(Vision)로 읽어 가짜 정답으로 넣는다 (D-010).

  uv run --extra ocr python -m hanparse_vl.figtext [--ds data/ds] [--raw data/raw]

- HWPX 에는 이미지 속 글자(일정표·포스터·차트 글자)가 없다. 모델이 그 글자를 읽어도 정답이 없어 감점되고,
  학습에서는 '이미지 속 글자는 건너뛰라'고 배우게 된다.
- 그래서 dataset.py 가 표시한 그림 상자마다 PDF 에서 그 영역을 원본 이미지 해상도로(배율 2~5) 다시 그려
  Vision 글자 인식(정확 모드, 한국어+영어)을 돌리고, 그림 블록을 `<figure>\\n이미지 속 글자\\n</figure>` 로 채운다.
- 사진·로고·흐린 화면 캡처는 OCR 이 깨진 글자를 낸다. 깨진 글자를 배우면 지어내는 습관이 생기므로
  '글자 위주 그림'(keep_text 규칙)만 글자를 넣고, 나머지는 빈 그림 블록으로 둔다(D-010a).
- 순서(D-020): 여러 단·상자 그림은 같은 높이의 왼쪽·오른쪽 글을 한 줄로 이어 붙이지 않도록 가장 넓은 빈 띠에서
  재귀로 잘라(XY-cut) 단마다 읽는다. 모델이 보는 쪽 이미지에서 글줄 높이 12px(약 6pt) 미만(사진 속 깨알 글씨)은 뺀다.
  항목 이름(짧은 글)과 값이 줄마다 나란한 곳은 단으로 자르지 않는다(포스터의 모집기간·신청방법 등).
  작은 글씨를 빼서 글자가 30% 넘게 줄어드는 그림은 반쪽 정답이 되므로 빈 그림 블록으로 둔다.
- 결과(OCR 조각)는 <ds>/figtext_v3.jsonl 에 쪽마다 저장해 두고(이어하기), {train,val,test}.jsonl 의 target_md 와
  그림 요소(text, ocr 필드)를 고쳐 쓴다. 여러 번 돌려도 결과가 같다.
- 이 글자는 사람이 확인한 정답이 아니라 OCR 결과다. 채점에서도 '그림 글자(가짜 정답)'로 따로 보고한다.
"""
from __future__ import annotations

import argparse, json, re
from pathlib import Path

FIG_BLOCK = re.compile(r"<figure\b[^>]*>.*?</figure>", re.S | re.I)
MIN_CONF = 0.3


def group_lines(obs: list[tuple[str, float, float, float, float]]) -> str:
    """OCR 조각 (글자, x, y, w, h; 원점 왼쪽 아래, 0~1) 을 줄 단위로 묶어 위→아래, 왼→오 순서 글로."""
    rows: list[list] = []
    for o in sorted(obs, key=lambda o: -(o[2] + o[4])):
        cy = o[2] + o[4] / 2
        for row in rows:
            lo, hi = row[0]
            if lo <= cy <= hi:  # 같은 줄: 세로 중심이 그 줄의 세로 범위 안
                row[1].append(o); break
        else:
            rows.append([(o[2], o[2] + o[4]), [o]])
    return "\n".join(" ".join(t for t, *_ in sorted(r[1], key=lambda o: o[1])) for r in rows).strip()


def xy_order(obs: list, min_x_gap: float = 1.0) -> str:
    """여러 단·상자로 된 그림을 사람이 읽는 순서로: 가로·세로 빈 띠 중 가장 넓은 곳에서 재귀로 자른다(XY-cut).
    세로로 자르는 띠(단 사이)는 줄 높이 중앙값의 min_x_gap 배보다 넓어야 한다(낱말 사이 여백은 자르지 않는다).
    더 자를 곳이 없으면 group_lines 로 줄을 묶는다. 조각은 (글자, x, y, w, h, ...; 원점 왼쪽 아래, 0~1)."""
    if len(obs) <= 1:
        return group_lines(obs)
    hs = sorted(o[4] for o in obs)
    med = hs[len(hs) // 2]
    cys = [o[2] + o[4] / 2 for o in obs]
    if max(cys) - min(cys) < 0.5 * med:  # 한 줄 높이에 다 있으면(넓은 여백을 둔 '이름 값' 등) 한 줄이다
        return group_lines(obs)

    def gaps(lo_hi):
        iv = sorted(lo_hi)
        out, end = [], iv[0][1]
        for a, b in iv[1:]:
            if a > end:
                out.append((a - end, (end + a) / 2))
            end = max(end, b)
        return out

    def label_value(at):
        """왼쪽이 짧은 항목 이름(6자 이하)이고 오른쪽 값이 그 두 배 이상 길며 줄마다 높이가 맞으면 항목-값 표(포스터의 모집기간·신청방법 등)다.
        이때 단으로 자르면 이름과 값이 떨어지므로 자르지 않는다."""
        left = [o for o in obs if o[1] + o[3] / 2 < at]
        right = [o for o in obs if o[1] + o[3] / 2 >= at]
        if not left or not right:
            return False
        def mlen(xs):
            v = sorted(len("".join(o[0].split())) for o in xs)
            return v[len(v) // 2]
        aligned = sum(any(abs((o[2] + o[4] / 2) - (q[2] + q[4] / 2)) < 0.5 * med for q in right) for o in left)
        return mlen(left) <= 6 and mlen(right) >= 2 * mlen(left) and aligned / len(left) >= 0.6

    ys = gaps([(o[2], o[2] + o[4]) for o in obs])
    xs = [g for g in gaps([(o[1], o[1] + o[3]) for o in obs]) if g[0] > min_x_gap * med and not label_value(g[1])]
    best = max([(g, "y", at) for g, at in ys] + [(g, "x", at) for g, at in xs], default=None)
    if best is None:
        return group_lines(obs)
    _, axis, at = best
    if axis == "y":  # 위 → 아래
        parts = [[o for o in obs if o[2] + o[4] / 2 > at], [o for o in obs if o[2] + o[4] / 2 <= at]]
    else:  # 왼 → 오른
        parts = [[o for o in obs if o[1] + o[3] / 2 < at], [o for o in obs if o[1] + o[3] / 2 >= at]]
    return "\n".join(t for t in (xy_order(p, min_x_gap) for p in parts) if t)


def legible(obs: list, fig_h_px: float, min_px: float = 12.0) -> list:
    """모델이 보는 쪽 이미지에서 글줄 높이가 min_px 보다 작은 조각(사진 속 깨알 글씨 등)은 뺀다.
    모델이 읽을 수 없는 글자를 정답에 두면 지어내기를 배운다."""
    return [o for o in obs if o[4] * fig_h_px >= min_px]


def fill_figures(target_md: str, texts: list[str]) -> str:
    """target_md 의 그림 블록을 차례대로 그림 글자로 채운다(이미 채운 블록도 다시 채운다)."""
    it = iter(texts)
    def sub(_m):
        t = next(it, "")
        return f"<figure>\n{t}\n</figure>" if t else "<figure></figure>"
    return FIG_BLOCK.sub(sub, target_md)


GOOD = re.compile(r"[가-힣A-Za-z0-9\s.,:;()\[\]<>~\-+/%·•※▶○●□■◆◇「」『』'\"!?&*=@#~∼①-⑳]")


def keep_text(text: str, min_lines: int = 3, min_chars: int = 30, min_good: float = 0.9, max_digits: float = 0.35) -> bool:
    """글자 위주 그림인가: 2자 이상 줄이 min_lines 개 이상, 공백 뺀 글자 min_chars 자 이상,
    한글 음절·영숫자·흔한 기호 비율 min_good 이상, 숫자 비율 max_digits 미만. (깨진 OCR 은 자모·낯선 기호가 섞이고 짧다)"""
    lines = [l for l in text.splitlines() if len(l.strip()) >= 2]
    chars = "".join(text.split())
    if len(lines) < min_lines or len(chars) < min_chars:
        return False
    if sum(ch.isdigit() for ch in chars) / len(chars) >= max_digits:
        return False  # 숫자 위주 = 차트로 본다. 차트는 표로 쓰는 형식이라(D-012a) 줄 글자 정답과 충돌하므로 비워 둔다
    return sum(bool(GOOD.match(ch)) for ch in chars) / len(chars) >= min_good


def vision_ocr(images) -> list[list[list]]:
    """PIL 이미지마다 OCR 조각 [글자, x, y, w, h, 확신도] 목록(원점 왼쪽 아래, 0~1). macOS 전용."""
    import io
    import objc, Vision
    from Foundation import NSData

    out = []
    for im in images:
        # 긴 반복에서 Objective-C 임시 객체가 쌓이지 않게 이미지마다 autorelease pool 을 비운다
        with objc.autorelease_pool():
            buf = io.BytesIO(); im.save(buf, "PNG"); raw = buf.getvalue()
            req = Vision.VNRecognizeTextRequest.alloc().init()
            req.setRecognitionLevel_(Vision.VNRequestTextRecognitionLevelAccurate)
            req.setUsesLanguageCorrection_(True)
            req.setRecognitionLanguages_(["ko-KR", "en-US"])
            h = Vision.VNImageRequestHandler.alloc().initWithData_options_(NSData.dataWithBytes_length_(raw, len(raw)), None)
            ok, _err = h.performRequests_error_([req], None)
            obs = []
            for r in (req.results() or []) if ok else []:
                c = r.topCandidates_(1)[0]
                if c.confidence() >= MIN_CONF:
                    b = r.boundingBox()
                    obs.append([str(c.string()), round(b.origin.x, 5), round(b.origin.y, 5), round(b.size.width, 5),
                                round(b.size.height, 5), round(float(c.confidence()), 3)])
            out.append(obs)
    return out


_EASY = None


def easyocr_ocr(images) -> list[list[list]]:
    """vision_ocr 와 같은 형식을 EasyOCR(한국어+영어)로 낸다. macOS 가 아닌 PC 용(D-037).
    EasyOCR 상자(픽셀, 원점 왼쪽 위 네 꼭짓점)를 감싸는 사각형으로 바꿔 원점 왼쪽 아래 0~1 좌표로 둔다.
    모델 파일은 미리 받아 둔 것만 쓴다(download_enabled=False)."""
    import numpy as np
    global _EASY
    if _EASY is None:
        import easyocr
        _EASY = easyocr.Reader(["ko", "en"], download_enabled=False, verbose=False)
    out = []
    for im in images:
        W, H = im.size
        obs = []
        for pts, text, conf in _EASY.readtext(np.asarray(im), batch_size=16):
            if conf < MIN_CONF or not text.strip():
                continue
            xs = [float(p[0]) for p in pts]; ys = [float(p[1]) for p in pts]
            obs.append([str(text), round(min(xs) / W, 5), round(1 - max(ys) / H, 5),
                        round((max(xs) - min(xs)) / W, 5), round((max(ys) - min(ys)) / H, 5), round(float(conf), 3)])
        out.append(obs)
    return out


def render_figures(page, boxes: list[list[float]], max_scale: float = 5.0):
    """그림 상자마다 PDF 영역을 그 안 이미지의 원본 해상도(배율 2~max_scale)로 그린다."""
    import pypdfium2.raw as pdfium_c

    W, H = page.get_size()
    objs = []
    for o in page.get_objects(filter=[pdfium_c.FPDF_PAGEOBJ_IMAGE], max_depth=4):
        l, b, r, t = o.get_bounds(); pw, _ph = o.get_px_size()
        if r > l:
            objs.append(((l + r) / 2, (b + t) / 2, pw / (r - l)))
    out = []
    for l, b, r, t in boxes:
        dens = [d for cx, cy, d in objs if l - 1 <= cx <= r + 1 and b - 1 <= cy <= t + 1]
        sc = min(max(max(dens, default=2.0), 2.0), max_scale)
        out.append((page.render(scale=sc, crop=(l, b, W - r, H - t)).to_pil().convert("RGB"), sc))
    return out


def main() -> None:
    import pypdfium2 as pdfium

    ap = argparse.ArgumentParser()
    ap.add_argument("--ds", default="data/ds")
    ap.add_argument("--raw", default="data/raw")
    ap.add_argument("--page-scale", type=float, default=2.0, help="dataset.py 가 쪽 이미지를 그린 배율(px/pt)")
    ap.add_argument("--min-px", type=float, default=12.0, help="쪽 이미지에서 이보다 낮은 글줄은 뺀다")
    ap.add_argument("--engine", default="vision", choices=["vision", "easyocr"],
                    help="OCR 엔진: vision(macOS 내장) 또는 easyocr(다른 PC, D-037). 조각 캐시 파일이 엔진마다 다르다")
    a = ap.parse_args()
    ds, raw = Path(a.ds), Path(a.raw)
    ocr = vision_ocr if a.engine == "vision" else easyocr_ocr
    # OCR 조각 그대로(v3). v2 는 줄로 묶은 글만 남겨 다시 묶을 수 없었다. 엔진이 다르면 조각도 달라 캐시를 나눈다
    cache_f = ds / ("figtext_v3.jsonl" if a.engine == "vision" else f"figtext_{a.engine}.jsonl")
    cache = {}
    if cache_f.exists():
        for line in open(cache_f):
            r = json.loads(line); cache[r["id"]] = r["figs"]
    done = 0
    with open(cache_f, "a") as cf:
        for split in ("train", "val", "test"):
            rows = [json.loads(l) for l in open(ds / f"{split}.jsonl")]
            n_fig = n_ocr = n_kept = 0
            for r in rows:
                figs = [e for e in r["elements"] if e["type"] == "figure"]
                if not figs:
                    continue
                boxes = [e["bbox"] for e in figs]
                if [f.get("bbox") for f in cache.get(r["id"], [])] != boxes:  # 없거나 그림 상자가 바뀌었으면 다시 읽는다
                    pdf = pdfium.PdfDocument(str(raw / r["doc"] / "doc.pdf"))
                    try:
                        page = pdf[r["page"] - 1]
                        crops = render_figures(page, boxes)
                        res = ocr([im for im, _ in crops])
                        cache[r["id"]] = [{"bbox": bx, "obs": obs, "scale": round(sc, 2)}
                                          for bx, obs, (_, sc) in zip(boxes, res, crops)]
                        for im, _ in crops:
                            im.close()
                    finally:
                        pdf.close()
                    cf.write(json.dumps({"id": r["id"], "figs": cache[r["id"]]}, ensure_ascii=False) + "\n")
                    cf.flush(); done += 1
                    if done % 100 == 0:
                        print(f"ocr {done} pages", flush=True)
                texts = []
                for e, f in zip(figs, cache[r["id"]]):
                    fig_h_px = (f["bbox"][3] - f["bbox"][1]) * a.page_scale
                    seen = legible(f["obs"], fig_h_px, a.min_px)
                    n_all = sum(len("".join(o[0].split())) for o in f["obs"])
                    n_seen = sum(len("".join(o[0].split())) for o in seen)
                    text = xy_order(seen)
                    # 읽을 수 없는 작은 글씨가 30% 넘게 빠지면 정답이 반쪽이 된다(제목만 남음) → 그림 전체를 빈 블록으로
                    kept = keep_text(text) and n_seen >= 0.7 * n_all
                    e["text"], e["ocr"] = (text if kept else ""), a.engine
                    e.pop("ocr_raw", None)
                    texts.append(e["text"])
                    n_ocr += bool(text); n_kept += kept
                r["target_md"] = fill_figures(r["target_md"], texts)
                n_fig += len(figs)
            with open(ds / f"{split}.jsonl", "w") as f:
                for r in rows:
                    f.write(json.dumps(r, ensure_ascii=False) + "\n")
            print(f"{split}: figures {n_fig}, ocr text {n_ocr}, kept (text-dominant) {n_kept}")


if __name__ == "__main__":
    main()
