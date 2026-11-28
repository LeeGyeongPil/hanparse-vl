"""쪽 데이터셋을 지도 미세조정(SFT) 대화 형식으로 내보낸다 (D-008).

  uv run python -m hanparse_vl.sft [--ds data/ds] [--out data/sft] [--max-chars 6000]

- 한 줄 = 쪽 하나: {"messages": [사용자(지시문), 모델(target_md)], "images": [쪽 이미지 절대 경로]}
- 지시문은 기준선과 같은 bench.PROMPT 를 쓴다(학습 전후를 같은 조건으로 비교하기 위해).
- 정답이 너무 긴 쪽(--max-chars 초과)은 학습 길이 한도를 넘기므로 뺀다. 평가(test)는 내보내지 않는다.
"""
from __future__ import annotations

import argparse, json
from pathlib import Path

from .bench import PROMPT


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ds", default="data/ds")
    ap.add_argument("--out", default="data/sft")
    ap.add_argument("--max-chars", type=int, default=6000)
    a = ap.parse_args()
    ds, out = Path(a.ds), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    for split, name in (("train", "train"), ("val", "valid")):
        n = skipped = 0
        with open(out / f"{name}.jsonl", "w") as f:
            for line in open(ds / f"{split}.jsonl"):
                r = json.loads(line)
                if not r["target_md"].strip() or len(r["target_md"]) > a.max_chars:
                    skipped += 1
                    continue
                f.write(json.dumps({"messages": [{"role": "user", "content": PROMPT},
                                                 {"role": "assistant", "content": r["target_md"]}],
                                    "images": [str((ds / r["image"]).resolve())]}, ensure_ascii=False) + "\n")
                n += 1
        print(f"{name}: {n} rows, {skipped} skipped")


if __name__ == "__main__":
    main()
