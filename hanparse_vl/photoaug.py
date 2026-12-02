"""인쇄된 문서 쪽을 휴대폰으로 찍은 사진 모양으로 바꿔 학습 데이터를 늘린다 (D-026).

  uv run python -m hanparse_vl.photoaug --src data/ds data/tsyn --out data/photo_print --train 600 --val 40 [--seed-tag pp]

- 목적: KoOCR 같은 평가 자료에는 사용자가 종이 문서를 폰으로 찍은 사진이 많다. 스캔·렌더 그대로의 학습 쪽에
  handwriting.photo()(책상 바탕·원근·조명·그림자·흰 균형)와 폰 카메라 흉내(크기 1400~2000px·가끔 흐림·JPEG 재압축·가끔 ±3° 회전)를 입힌다.
- 정답(target_md)과 표 구조(elements)는 그대로 둔다. 사진 변환으로 좌표가 틀어지므로 elements 의 bbox 와 image_area 는 뺀다
  (sft 는 target_md 와 image 만 쓴다).
- 각 원본 폴더의 train.jsonl 은 train 으로, val.jsonl 은 val 로만 쓴다(test·평가 문서는 쓰지 않는다).
  원래 문서 id 는 src_doc 에 남겨 평가 문서 제외 검사를 그대로 할 수 있게 한다.
- 고르기: sha1("<seed-tag>:<원본 id>") 순으로 정렬해 앞에서 자른다. 원본이 둘 이상이면 앞에서부터 7:3(ds:tsyn 식) 비율로 나눠 담는다.
  정답이 비었거나 5,500자를 넘는 쪽은 뺀다.
- 결정성: 난수는 새 쪽 id 의 해시로 심는다. 같은 인자로 다시 돌리면 같은 쪽·같은 이미지가 나온다.
- 출력: <out>/{train,val}.jsonl, <out>/img/<새 id>.jpg, <out>/stats.json
"""
from __future__ import annotations

import argparse, hashlib, json, random
from pathlib import Path

from PIL import Image, ImageFilter

from .handwriting import photo

MAX_CHARS = 5500
DROP_FIELDS = ("image_area",)  # 사진 변환 뒤 값이 틀어지는 쪽 단위 좌표성 필드


def _h(s: str) -> str:
    return hashlib.sha1(s.encode()).hexdigest()


def _weights(n_src: int) -> list[float]:
    """원본이 둘 이상이면 첫째 0.7, 나머지가 0.3 을 나눠 갖는다."""
    return [1.0] if n_src == 1 else [0.7] + [0.3 / (n_src - 1)] * (n_src - 1)


def _candidates(src: Path, split: str, tag: str) -> list[dict]:
    """한 원본의 split 후보를 해시 순으로 돌려준다(빈·너무 긴 정답은 제외)."""
    rows = []
    f = src / f"{split}.jsonl"
    if not f.exists():
        return rows
    for line in open(f):
        r = json.loads(line)
        t = r.get("target_md", "")
        if not t.strip() or len(t) > MAX_CHARS:
            continue
        rows.append((_h(f"{tag}:{r['id']}"), r))
    rows.sort(key=lambda x: x[0])
    return [r for _, r in rows]


def select(srcs: list[Path], split: str, n: int, tag: str) -> list[tuple[Path, dict]]:
    """원본별 목표 수(비율)만큼 해시 순 앞에서 고른다. 부족분은 남은 후보로 채운다."""
    cands = [_candidates(s, split, tag) for s in srcs]
    w = _weights(len(srcs))
    quota = [int(round(n * x)) for x in w]
    quota[0] += n - sum(quota)
    picked = [min(q, len(c)) for q, c in zip(quota, cands)]
    short = n - sum(picked)
    for i, c in enumerate(cands):  # 부족분은 여유 있는 원본에서 채운다
        extra = min(short, len(c) - picked[i])
        picked[i] += extra
        short -= extra
    return [(s, r) for s, c, k in zip(srcs, cands, picked) for r in c[:k]]


def phone(im: Image.Image, rng: random.Random) -> Image.Image:
    """사진 모양(photo) 뒤에 폰 카메라 흉내: 크기·흐림·가끔 회전."""
    im = photo(im.convert("RGB"), rng)
    long_side = rng.randint(1400, 2000)
    sc = long_side / max(im.size)
    im = im.resize((max(1, round(im.width * sc)), max(1, round(im.height * sc))), Image.LANCZOS)
    if rng.random() < 0.5:
        im = im.filter(ImageFilter.GaussianBlur(rng.uniform(0, 0.8)))
    if rng.random() < 0.15:
        im = im.rotate(rng.uniform(-3, 3), Image.BICUBIC, expand=True, fillcolor=im.getpixel((0, 0)))
    return im


def build(srcs: list[Path], out: Path, n_train: int, n_val: int, tag: str = "pp") -> dict:
    out = Path(out)
    (out / "img").mkdir(parents=True, exist_ok=True)
    stats: dict = {"seed_tag": tag, "counts": {}, "mean_target_chars": {}}
    for split, n in (("train", n_train), ("val", n_val)):
        rows, per_src, total = [], {}, 0
        for src, r in select(srcs, split, n, tag):
            nid = f"pp_{src.name}_{r['id']}"
            rng = random.Random(int(_h(nid), 16))
            im = phone(Image.open(src / r["image"]), rng)
            im.save(out / "img" / f"{nid}.jpg", "JPEG", quality=rng.randint(60, 90))
            new = {k: v for k, v in r.items() if k not in DROP_FIELDS}
            new.update(id=nid, doc=nid, src_doc=r["doc"], image=f"img/{nid}.jpg", split=split)
            new["elements"] = [{k: v for k, v in e.items() if k != "bbox"} for e in r.get("elements", [])]
            new["meta"] = {**r.get("meta", {}), "photo": True}
            rows.append(new)
            per_src[src.name] = per_src.get(src.name, 0) + 1
            total += len(r["target_md"])
        with open(out / f"{split}.jsonl", "w") as f:
            for new in rows:
                f.write(json.dumps(new, ensure_ascii=False) + "\n")
        stats["counts"][split] = {"total": len(rows), **per_src}
        stats["mean_target_chars"][split] = round(total / len(rows), 1) if rows else 0
    (out / "stats.json").write_text(json.dumps(stats, ensure_ascii=False, indent=2))
    return stats


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", nargs="+", required=True, help="원본 데이터 폴더({train,val}.jsonl + img/)")
    ap.add_argument("--out", default="data/photo_print")
    ap.add_argument("--train", type=int, default=600)
    ap.add_argument("--val", type=int, default=40)
    ap.add_argument("--seed-tag", default="pp")
    a = ap.parse_args()
    print(json.dumps(build([Path(s) for s in a.src], Path(a.out), a.train, a.val, a.seed_tag), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
