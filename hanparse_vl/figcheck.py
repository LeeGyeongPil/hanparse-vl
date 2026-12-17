"""그림 글자 가짜 정답을 두 OCR 의 일치로 거른다 — macOS Vision 이 없는 PC 용 (D-037).

  python -m hanparse_vl.figcheck crops --ds data/ds_mois --raw data/raw_mois          (pypdfium2 가 있는 환경)
  python -m hanparse_vl.figcheck read  --ds data/ds_mois --model <Qwen 모델 폴더>      (vLLM 환경, GPU)
  python -m hanparse_vl.figcheck apply --ds data/ds_mois [--min-sim 0.8]

- figtext --engine easyocr 의 EasyOCR 글자는 오타가 잦다(예: 하세외·방판길·쉽터). 틀린 글자를 배우면 지어내는 습관이 생긴다.
- 그래서 figtext 규칙(읽을 수 있는 크기·글자 위주 그림)을 통과한 그림만 후보로, 같은 그림 영역(원본 해상도로 다시 그린 것)을
  기본 VLM 에게 한 번 더 읽힌다. VLM 글에서 EasyOCR 글(읽을 수 있는 크기만)에 글자가 거의 없는 줄을 빼고(trim_vlm),
  두 글의 글자 구성 일치도(canon 글자 묶음의 F1, 순서 무시)가 --min-sim 이상이면 VLM 글(오타가 적다)을 정답으로 쓰고,
  아니면 빈 그림 블록으로 둔다. 서로 다른 두 OCR 이 같은 글자들을 낸 그림만 남기는 것이다.
  편집 거리로 재면 두 OCR 의 읽는 순서 차이(XY-cut 대 VLM)와 EasyOCR 오타 때문에 0.9 이상이 7% 뿐이었다(160개 중 11개).
- crops: 후보 그림을 <ds>/figcrops/<쪽 id>__<번호>.png 로 그리고 목록 figcrops.jsonl(EasyOCR 글 포함)을 쓴다.
- read: 목록의 그림마다 VLM 글을 figcrops_vlm.jsonl 에 쓴다(이어하기). 탐욕 디코딩, 생각 끔.
- apply: {train,val,test}.jsonl 의 그림 블록과 그림 요소(text, ocr)를 다시 채운다. 여러 번 돌려도 같다.
"""
from __future__ import annotations

import argparse, json, re
from pathlib import Path

READ_PROMPT = ("이 그림 속 글자를 사람이 읽는 순서대로 줄마다 그대로 옮겨 적으세요. "
               "글자만 쓰고, 그림 설명·꾸밈 기호·표 태그는 쓰지 마세요. 보이지 않는 글자를 지어내지 마세요.")


def candidates(ds: Path, page_scale: float = 2.0, min_px: float = 12.0):
    """figtext(EasyOCR) 조각에서 figtext 규칙을 통과한 그림: (쪽 id, 그림 번호, 상자, 줄 글)."""
    from .figtext import keep_text, legible, xy_order
    for line in open(ds / "figtext_easyocr.jsonl"):
        r = json.loads(line)
        for k, f in enumerate(r["figs"]):
            seen = legible(f["obs"], (f["bbox"][3] - f["bbox"][1]) * page_scale, min_px)
            n_all = sum(len("".join(o[0].split())) for o in f["obs"])
            n_seen = sum(len("".join(o[0].split())) for o in seen)
            text = xy_order(seen)
            if keep_text(text) and n_seen >= 0.7 * n_all:
                yield r["id"], k, f["bbox"], text


def crops(ds: Path, raw: Path) -> None:
    import pypdfium2 as pdfium
    from .figtext import render_figures
    rows = {}
    for sp in ("train", "val", "test"):
        for l in open(ds / f"{sp}.jsonl"):
            r = json.loads(l); rows[r["id"]] = r
    out = ds / "figcrops"; out.mkdir(exist_ok=True)
    n = 0
    with open(ds / "figcrops.jsonl", "w") as fh:
        for pid, k, box, text in candidates(ds):
            r = rows.get(pid)
            if r is None:
                continue
            f = out / f"{pid}__{k}.png"
            if not f.exists():
                pdf = pdfium.PdfDocument(str(raw / r["doc"] / "doc.pdf"))
                try:
                    (im, _sc), = render_figures(pdf[r["page"] - 1], [box])
                    im.save(f); im.close()
                finally:
                    pdf.close()
            fh.write(json.dumps({"id": pid, "k": k, "image": str(f), "easyocr": text}, ensure_ascii=False) + "\n")
            n += 1
    print(f"[figcheck] crops {n} -> {out}")


def read(ds: Path, model: str, max_pixels: int) -> None:
    from PIL import Image
    from transformers import AutoProcessor
    from vllm import LLM, SamplingParams
    items = [json.loads(l) for l in open(ds / "figcrops.jsonl")]
    done_f = ds / "figcrops_vlm.jsonl"
    done = {(d["id"], d["k"]) for d in map(json.loads, open(done_f))} if done_f.exists() else set()
    todo = [it for it in items if (it["id"], it["k"]) not in done]
    print(f"[figcheck] read {len(todo)} of {len(items)}", flush=True)
    if not todo:
        return
    llm = LLM(model=model, quantization="fp8", max_model_len=4096, max_num_seqs=4, enforce_eager=True,
              gpu_memory_utilization=0.80, kv_cache_memory_bytes=int(0.6 * 2**30), max_num_batched_tokens=4096,
              limit_mm_per_prompt={"image": 1}, mm_processor_kwargs={"max_pixels": max_pixels}, seed=0)
    proc = AutoProcessor.from_pretrained(model)
    msgs = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": READ_PROMPT}]}]
    prompt = proc.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False, enable_thinking=False)
    sp = SamplingParams(temperature=0.0, max_tokens=1536)
    with open(done_f, "a") as fh:
        for i in range(0, len(todo), 32):
            part = todo[i: i + 32]
            reqs = []
            for it in part:
                with Image.open(it["image"]) as im:
                    reqs.append({"prompt": prompt, "multi_modal_data": {"image": im.convert("RGB")}})
            for it, r in zip(part, llm.generate(reqs, sp, use_tqdm=False)):
                fh.write(json.dumps({"id": it["id"], "k": it["k"], "vlm": r.outputs[0].text.strip()},
                                    ensure_ascii=False) + "\n")
            fh.flush()
            print(f"[figcheck] read {min(i + 32, len(todo))}/{len(todo)}", flush=True)


def similarity(a: str, b: str) -> float:
    """글자 구성 일치도: canon 글자 묶음(순서 무시)의 F1. 두 OCR 의 읽는 순서(XY-cut 대 VLM)가 달라도 같은 글이면 높다."""
    from collections import Counter
    from .bench import canon
    A, B = Counter(canon(a)), Counter(canon(b))
    i = sum((A & B).values())
    return 2 * i / max(sum(A.values()) + sum(B.values()), 1)


MD = re.compile(r"^\s*(?:#{1,6}\s+|[-*•]\s+)|\*\*|`{3}.*$")


def trim_vlm(vlm: str, easy: str, min_hit: float = 0.5) -> str:
    """VLM 글에서 EasyOCR(읽을 수 있는 크기만 남긴 글)에 글자가 거의 없는 줄은 뺀다.
    고해상도 그림에서만 보이는 깨알 글씨나 지어낸 줄을 쪽 이미지 기준 정답에 넣지 않으려는 것(D-020 의 글줄 높이 규칙과 같은 뜻).
    마크다운 꾸밈(제목 #, 글머리 -, 굵게 **)은 벗긴다."""
    from collections import Counter
    from .bench import canon
    E = Counter(canon(easy))
    out = []
    for line in vlm.splitlines():
        line = MD.sub("", line).strip()
        L = Counter(canon(line))
        if L and sum((L & E).values()) / sum(L.values()) >= min_hit:
            out.append(line)
    return "\n".join(out)


def apply(ds: Path, min_sim: float) -> None:
    from .figtext import fill_figures, keep_text
    easy = {(d["id"], d["k"]): d["easyocr"] for d in map(json.loads, open(ds / "figcrops.jsonl"))}
    vlm = {(d["id"], d["k"]): d["vlm"] for d in map(json.loads, open(ds / "figcrops_vlm.jsonl"))}
    sims, kept = [], {}
    for key, e in easy.items():
        if key in vlm:
            t = trim_vlm(vlm[key], e)
            s = similarity(e, t); sims.append(s)
            if s >= min_sim and keep_text(t):
                kept[key] = t
    for sp in ("train", "val", "test"):
        f = ds / f"{sp}.jsonl"
        rows = [json.loads(l) for l in open(f)]
        n_fig = n_kept = 0
        for r in rows:
            figs = [e for e in r["elements"] if e["type"] == "figure"]
            if not figs:
                continue
            texts = []
            for k, e in enumerate(figs):
                t = kept.get((r["id"], k), "")
                e["text"], e["ocr"] = t, "easyocr+vlm"
                texts.append(t); n_kept += bool(t)
            n_fig += len(figs)
            r["target_md"] = fill_figures(r["target_md"], texts)
        f.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
        print(f"[figcheck] {sp}: figures {n_fig}, text kept {n_kept}")
    sims.sort()
    q = lambda p: round(sims[int(p * (len(sims) - 1))], 3) if sims else None
    stats = {"candidates": len(easy), "read": len(sims), "kept": len(kept), "min_sim": min_sim,
             "sim_p10": q(0.1), "sim_p50": q(0.5), "sim_p90": q(0.9)}
    (ds / "figcheck_stats.json").write_text(json.dumps(stats, ensure_ascii=False, indent=1))
    print("[figcheck]", json.dumps(stats, ensure_ascii=False))


def main() -> None:
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    c = sp.add_parser("crops"); c.add_argument("--ds", required=True); c.add_argument("--raw", required=True)
    r = sp.add_parser("read"); r.add_argument("--ds", required=True); r.add_argument("--model", required=True)
    r.add_argument("--max-pixels", type=int, default=2048 * 32 * 32)
    p = sp.add_parser("apply"); p.add_argument("--ds", required=True); p.add_argument("--min-sim", type=float, default=0.8)
    a = ap.parse_args()
    if a.cmd == "crops":
        crops(Path(a.ds), Path(a.raw))
    elif a.cmd == "read":
        read(Path(a.ds), a.model, a.max_pixels)
    else:
        apply(Path(a.ds), a.min_sim)


if __name__ == "__main__":
    main()
