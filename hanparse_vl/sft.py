"""쪽 데이터셋을 지도 미세조정(SFT) 대화 형식으로 내보낸다 (D-008).

  uv run python -m hanparse_vl.sft [--ds data/ds] [--extra data/charts] [--out data/sft] [--max-chars 6000]

- 한 줄 = 쪽 하나: {"messages": [사용자(지시문), 모델(target_md)], "images": [쪽 이미지 절대 경로]}
- 지시문은 --prompt 판(bench.PROMPTS)을 쓴다. 실행(mlx_run)도 같은 판을 써야 학습 전후를 같은 조건으로 비교한다.
- --extra 로 다른 데이터 폴더(예: charts.py 의 차트 → 표)를 같은 형식으로 섞는다. 줄 순서는 id 해시로 섞어 고정한다.
  폴더 뒤에 `:N` 을 붙이면(예: data/tlong:2) 학습 분할에서 그 폴더의 줄을 N 번 넣어 뽑힐 몫을 올린다(D-029).
  검증 분할은 한 번만 넣는다. 되풀이한 줄은 id 에 회차를 붙여 해시하므로 원래 줄과 떨어져 섞인다.
- 정답의 사용자 정의 영역 글자(HWP 글꼴 전용 기호)는 이미지로 코드값을 알 수 없으므로 지운다(채점도 같이 지운다).
- 정답이 너무 긴 쪽(--max-chars 초과)은 학습 길이 한도를 넘기므로 뺀다. 평가(test)는 내보내지 않는다.
- --compact-tables: 표의 생략 가능한 닫는 태그를 뺀다(같은 HTML 표, 토큰 약 30% 감소, D-023 시험). 채점은 두 형식을 똑같이 읽는다.
"""
from __future__ import annotations

import argparse, hashlib, json
from pathlib import Path


def parse_source(spec: str) -> tuple[Path, int]:
    """'data/tlong:2' → (Path('data/tlong'), 2). 숫자 접미가 없으면 1번."""
    head, sep, tail = spec.rpartition(":")
    if sep and tail.isdigit() and head:
        n = int(tail)
        if n < 1:
            raise ValueError(f"repeat must be >= 1: {spec}")
        return Path(head), n
    return Path(spec), 1

from .bench import PROMPT_DEFAULT, PROMPTS, PUA, compact_tables


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ds", default="data/ds")
    ap.add_argument("--out", default="data/sft")
    ap.add_argument("--max-chars", type=int, default=6000)
    ap.add_argument("--prompt", default=PROMPT_DEFAULT, choices=sorted(PROMPTS), help="지시문 판")
    ap.add_argument("--extra", nargs="*", default=[],
                    help="함께 내보낼 다른 데이터 폴더({train,val}.jsonl + img/). '폴더:N' 이면 학습 분할에 N 번 넣는다")
    ap.add_argument("--compact-tables", action="store_true", help="표 닫는 태그 생략(D-023)")
    a = ap.parse_args()
    fmt = compact_tables if a.compact_tables else (lambda x: x)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    for split, name in (("train", "train"), ("val", "valid")):
        rows, skipped = [], 0
        for ds, rep in [(Path(a.ds), 1)] + [parse_source(x) for x in a.extra]:
            if split != "train":
                rep = 1
            for line in open(ds / f"{split}.jsonl"):
                r = json.loads(line)
                if not r["target_md"].strip() or len(r["target_md"]) > a.max_chars:
                    skipped += 1
                    continue
                row = {"messages": [{"role": "user", "content": PROMPTS[a.prompt]},
                                    {"role": "assistant", "content": fmt(PUA.sub("", r["target_md"]))}],
                       "images": [str((ds / r["image"]).resolve())]}
                for k in range(rep):
                    key = r["id"] if k == 0 else f"{r['id']}#r{k}"
                    rows.append((hashlib.sha1(key.encode()).hexdigest(), row))
        with open(out / f"{name}.jsonl", "w") as f:
            for _, row in sorted(rows, key=lambda x: x[0]):
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
        print(f"{name}: {len(rows)} rows, {skipped} skipped")


if __name__ == "__main__":
    main()
