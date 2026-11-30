"""쪽 데이터셋을 지도 미세조정(SFT) 대화 형식으로 내보낸다 (D-008).

  uv run python -m hanparse_vl.sft [--ds data/ds] [--extra data/charts] [--out data/sft] [--max-chars 6000]

- 한 줄 = 쪽 하나: {"messages": [사용자(지시문), 모델(target_md)], "images": [쪽 이미지 절대 경로]}
- 지시문은 --prompt 판(bench.PROMPTS)을 쓴다. 실행(mlx_run)도 같은 판을 써야 학습 전후를 같은 조건으로 비교한다.
- --extra 로 다른 데이터 폴더(예: charts.py 의 차트 → 표)를 같은 형식으로 섞는다. 줄 순서는 id 해시로 섞어 고정한다.
- 정답의 사용자 정의 영역 글자(HWP 글꼴 전용 기호)는 이미지로 코드값을 알 수 없으므로 지운다(채점도 같이 지운다).
- 정답이 너무 긴 쪽(--max-chars 초과)은 학습 길이 한도를 넘기므로 뺀다. 평가(test)는 내보내지 않는다.
- --compact-tables: 표의 생략 가능한 닫는 태그를 뺀다(같은 HTML 표, 토큰 약 30% 감소, D-023 시험). 채점은 두 형식을 똑같이 읽는다.
"""
from __future__ import annotations

import argparse, hashlib, json
from pathlib import Path

from .bench import PROMPT_DEFAULT, PROMPTS, PUA, compact_tables


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ds", default="data/ds")
    ap.add_argument("--out", default="data/sft")
    ap.add_argument("--max-chars", type=int, default=6000)
    ap.add_argument("--prompt", default=PROMPT_DEFAULT, choices=sorted(PROMPTS), help="지시문 판")
    ap.add_argument("--extra", nargs="*", default=[], help="함께 내보낼 다른 데이터 폴더({train,val}.jsonl + img/)")
    ap.add_argument("--compact-tables", action="store_true", help="표 닫는 태그 생략(D-023)")
    a = ap.parse_args()
    fmt = compact_tables if a.compact_tables else (lambda x: x)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    for split, name in (("train", "train"), ("val", "valid")):
        rows, skipped = [], 0
        for ds in [Path(a.ds)] + [Path(x) for x in a.extra]:
            for line in open(ds / f"{split}.jsonl"):
                r = json.loads(line)
                if not r["target_md"].strip() or len(r["target_md"]) > a.max_chars:
                    skipped += 1
                    continue
                rows.append((hashlib.sha1(r["id"].encode()).hexdigest(),
                             {"messages": [{"role": "user", "content": PROMPTS[a.prompt]},
                                           {"role": "assistant", "content": fmt(PUA.sub("", r["target_md"]))}],
                              "images": [str((ds / r["image"]).resolve())]}))
        with open(out / f"{name}.jsonl", "w") as f:
            for _, row in sorted(rows, key=lambda x: x[0]):
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
        print(f"{name}: {len(rows)} rows, {skipped} skipped")


if __name__ == "__main__":
    main()
