"""그림 영역 속 글자를 macOS 내장 OCR(Vision)로 읽어 가짜 정답으로 넣는다 (D-010).

  uv run --extra ocr python -m hanparse_vl.figtext [--ds data/ds] [--raw data/raw]

- HWPX 에는 이미지 속 글자(일정표·포스터·차트 글자)가 없다. 모델이 그 글자를 읽어도 정답이 없어 감점되고,
  학습에서는 '이미지 속 글자는 건너뛰라'고 배우게 된다.
- 그래서 dataset.py 가 표시한 그림 상자마다 PDF 에서 그 영역을 원본 이미지 해상도로(배율 2~5) 다시 그려
  Vision 글자 인식(정확 모드, 한국어+영어)을 돌리고, 그림 블록을 `<figure>\\n이미지 속 글자\\n</figure>` 로 채운다.
- 사진·로고·흐린 화면 캡처는 OCR 이 깨진 글자를 낸다. 깨진 글자를 배우면 지어내는 습관이 생기므로
  '글자 위주 그림'(keep_text 규칙)만 글자를 넣고, 나머지는 빈 그림 블록으로 둔다(D-010a).
- 결과는 <ds>/figtext.jsonl 에 쪽마다 저장해 두고(이어하기), {train,val,test}.jsonl 의 target_md 와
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


def vision_ocr(images) -> list[tuple[str, float]]:
    """PIL 이미지마다 (글자, 평균 확신도). macOS 전용."""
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
            obs, confs = [], []
            for r in (req.results() or []) if ok else []:
                c = r.topCandidates_(1)[0]
                if c.confidence() >= MIN_CONF:
                    b = r.boundingBox()
                    obs.append((str(c.string()), b.origin.x, b.origin.y, b.size.width, b.size.height))
                    confs.append(float(c.confidence()))
            out.append((group_lines(obs), round(sum(confs) / len(confs), 3) if confs else 0.0))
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
    a = ap.parse_args()
    ds, raw = Path(a.ds), Path(a.raw)
    cache_f = ds / "figtext_v2.jsonl"  # 원본 해상도 재인식 결과(v1 = 쪽 이미지 영역 OCR 은 쓰지 않는다)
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
                        res = vision_ocr([im for im, _ in crops])
                        cache[r["id"]] = [{"bbox": bx, "text": t, "conf": cf_, "scale": round(sc, 2)}
                                          for bx, (t, cf_), (_, sc) in zip(boxes, res, crops)]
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
                    kept = keep_text(f["text"])
                    e["text"], e["ocr"] = (f["text"] if kept else ""), "vision"
                    e.pop("ocr_raw", None)
                    texts.append(e["text"])
                    n_ocr += bool(f["text"]); n_kept += kept
                r["target_md"] = fill_figures(r["target_md"], texts)
                n_fig += len(figs)
            with open(ds / f"{split}.jsonl", "w") as f:
                for r in rows:
                    f.write(json.dumps(r, ensure_ascii=False) + "\n")
            print(f"{split}: figures {n_fig}, ocr text {n_ocr}, kept (text-dominant) {n_kept}")


if __name__ == "__main__":
    main()
