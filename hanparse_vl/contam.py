"""평가 쪽과 학습 글의 겹침 찾기: 같은 보도자료가 여러 기관에서 나와 평가 쪽 문단이 학습 답에 그대로 들어 있을 수 있다.

  uv run python -m hanparse_vl.contam --train data/sft_v9/train.jsonl [--train other.jsonl ...] --sets dev_vt test_vt asm [--min-len 30] [--threshold 0.5]

- 학습 파일은 한 줄에 `messages` 목록이 든 JSON 이다. assistant 메시지의 글을 canon 으로 정리해 한 문자열로 잇는다.
- 평가 쪽마다 `para` 요소를 canon 으로 정리하고 min-len 글자 이상인 문단만 본다. 학습 문자열에 통째로 들어 있으면 겹침이다.
- 겹친 글자 비율이 threshold 이상인 쪽은 오염 쪽이다. 결과는 정답 파일 옆 `contam_<세트>.json` 에 쓰고,
  bench score 가 있으면 읽어 오염 쪽을 뺀 글자 점수(text_1mCER_clean)를 함께 낸다.
"""
from __future__ import annotations

import argparse, json
from pathlib import Path

from .bench import canon, gt_file


def assistant_text(rec: dict) -> list[str]:
    out = []
    for m in rec.get("messages", []):
        if m.get("role") != "assistant":
            continue
        c = m.get("content")
        if isinstance(c, list):
            c = "".join(x.get("text", "") for x in c if isinstance(x, dict) and x.get("type") == "text")
        if isinstance(c, str):
            out.append(c)
    return out


def load_train(paths: list[str]) -> tuple[str, int]:
    parts, n = [], 0
    for p in paths:
        with open(p) as f:
            for line in f:
                if not line.strip():
                    continue
                n += 1
                parts += [canon(t) for t in assistant_text(json.loads(line))]
    return "\n".join(parts), n


def check_set(gset: str, train: str, min_len: int, threshold: float) -> dict:
    pages = {}
    for pg in json.load(open(gt_file(gset))):
        paras = [canon(e.get("text", "")) for e in pg["elements"] if e["type"] == "para"]
        paras = [t for t in paras if t and len(t) >= min_len]
        if not paras:
            continue
        hits = [t for t in paras if t in train]
        c, hc = sum(map(len, paras)), sum(map(len, hits))
        pages[pg["id"]] = {"paras": len(paras), "hit": len(hits), "chars": c, "hit_chars": hc, "ratio": round(hc / c, 4)}
    return pages


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", action="append", required=True)
    ap.add_argument("--sets", nargs="+", required=True)
    ap.add_argument("--min-len", type=int, default=30)
    ap.add_argument("--threshold", type=float, default=0.5)
    a = ap.parse_args()
    train, n = load_train(a.train)
    for gset in a.sets:
        pages = check_set(gset, train, a.min_len, a.threshold)
        bad = sorted(i for i, v in pages.items() if v["ratio"] >= a.threshold)
        out = {"train": a.train, "train_records": n, "min_len": a.min_len, "threshold": a.threshold,
               "pages": pages, "contaminated": bad}
        f = gt_file(gset).parent / f"contam_{gset}.json"
        json.dump(out, open(f, "w"), ensure_ascii=False, indent=1)
        v = list(pages.values())
        print(f"{gset}: pages {len(v)}, contaminated {len(bad)}, hit paras {sum(x['hit'] for x in v)}/{sum(x['paras'] for x in v)}, "
              f"hit chars {sum(x['hit_chars'] for x in v)}/{sum(x['chars'] for x in v)} → {f}")


if __name__ == "__main__":
    main()
