"""KoOCR-Bench v2 하네스: 평가 세트 만들기 → (mlx_run 실행) → 제출 파일 변환 → 공식 채점 (D-014).

  # 벤치마크 받기(평가 전용, 학습 금지): huggingface.co/datasets/schift-io/koocr-bench-v2 → data/koocr
  uv run python -m hanparse_vl.koocr gt [--per-slice 5]               → data/bench/gt_koocr[_s5].json (--set koocr[_s5])
  uv run python -m hanparse_vl.koocr gt --slices tables kostat_wide accounting_table --name koocr_tab   → 표 분야만
  uv run --extra mlx python -m hanparse_vl.mlx_run ... --set koocr_s5 --tag <이름>
  uv run python -m hanparse_vl.koocr score --tag <이름> --set koocr_s5 [--python data/koocr/.venv/bin/python]
  uv run python -m hanparse_vl.koocr exclude                           → data/koocr_exclude.txt(수집에서 뺄 문서 번호)

- 제출 텍스트: 우리 출력에서 설명 `<desc>` 를 빼고, 그림 블록 표시는 벗겨 그 안 글자만 남긴다(채점기는 HTML 표만 표로 읽고
  나머지 태그는 지운다).
- 채점은 벤치마크의 score.sh(v1.3r 채점기)와 종합 v3 가중치(koocr_total_v3.py)를 그대로 쓴다. 표본 실행이면 없는 쪽은
  'missing' 으로 세고 평균에서 빠진다(종합 점수는 표본 기준 참고치).
- 이 벤치마크는 평가 전용이다. 쪽 이미지·정답을 학습에 쓰지 않고, 같은 원문서가 수집에 섞이지 않게 문서 번호를 뺀다.
"""
from __future__ import annotations

import argparse, hashlib, json, re, subprocess
from pathlib import Path

from .bench import BL, expand_tables, gt_file, pred_dir
from .describe import DESC

ROOT = Path("data/koocr")
FIG_TAG = re.compile(r"</?figure\b[^>]*>", re.I)


def build_gt(root: Path, per_slice: int, slices: list[str] | None = None, name: str = "") -> str:
    rows = [json.loads(l) for l in open(root / "manifest.jsonl")]
    rows = [r for r in rows if "full" in r["tier"] and (not slices or r["slice"] in slices)]
    if per_slice:
        rows.sort(key=lambda r: hashlib.sha1(r["id"].encode()).hexdigest())
        seen: dict[str, int] = {}
        picked = []
        for r in rows:
            if seen.get(r["slice"], 0) < per_slice:
                picked.append(r); seen[r["slice"]] = seen.get(r["slice"], 0) + 1
        rows = picked
    name = name or (f"koocr_s{per_slice}" if per_slice else "koocr")
    gt = [{"id": r["id"].replace("/", "__"), "kid": r["id"], "slice": r["slice"],
           "image": str((root / r["image"]).resolve()), "image_area": 0.0, "kind": r["slice"], "elements": []}
          for r in rows]
    BL.mkdir(parents=True, exist_ok=True)
    json.dump(gt, open(gt_file(name), "w"), ensure_ascii=False, indent=1)
    print(f"{name}: {len(gt)} pages, slices {sorted({g['slice'] for g in gt})}")
    return name


def submission_text(md: str) -> str:
    return FIG_TAG.sub("\n", expand_tables(DESC.sub("", md))).strip()


def score(tag: str, gset: str, python: str, root: Path) -> None:
    gt = json.load(open(gt_file(gset)))
    pdir = pred_dir("mlx", tag)
    sub = pdir / f"_koocr_{gset}.jsonl"
    n = 0
    with open(sub, "w") as f:
        for g in gt:
            p = pdir / f"{g['id']}.md"
            if p.exists():
                f.write(json.dumps({"id": g["kid"], "text": submission_text(p.read_text())}, ensure_ascii=False) + "\n")
                n += 1
    env_py = str(Path(python).absolute()) if Path(python).exists() else python  # resolve() 는 venv 링크를 풀어 버린다
    dump = pdir / f"_koocr_{gset}.pages.jsonl"
    run = subprocess.run(["bash", str(root / "score.sh"), f"{tag}={sub.resolve()}"], capture_output=True, text=True,
                         env={"PATH": "/usr/bin:/bin", "PYTHON": env_py, "DUMP": str(dump.resolve())})
    if run.returncode:
        raise SystemExit(f"score.sh failed:\n{run.stderr[-2000:]}")
    out = run.stdout
    tot = subprocess.run([env_py, str((root / "scorer" / "koocr_total_v3.py").resolve())], input=out,
                         capture_output=True, text=True)
    # 일부 분야만 고른 세트(표 분야만 등)는 종합 점수를 못 낸다: 분야별 점수는 그대로 남긴다
    total = tot.stdout if tot.returncode == 0 else f"(total skipped: {tot.stderr.strip().splitlines()[-1:]})\n"
    (pdir / f"_koocr_{gset}.txt").write_text(out + "\n" + total)
    print(f"submitted {n}/{len(gt)} pages\n{out}\n{total}")


def exclude(root: Path, out: Path) -> None:
    """벤치마크 쪽의 원문서 번호(9자리)를 모아, 수집에서 빼도록 적는다."""
    ids = sorted({m.group(1) for l in open(root / "manifest.jsonl")
                  for m in [re.search(r"(\d{9})", json.loads(l)["id"])] if m})
    out.write_text("\n".join(ids) + "\n")
    print(f"{len(ids)} ids → {out}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=str(ROOT))
    sp = ap.add_subparsers(dest="cmd", required=True)
    g = sp.add_parser("gt"); g.add_argument("--per-slice", type=int, default=0)
    g.add_argument("--slices", nargs="*", help="이 분야만(예: tables kostat_wide accounting_table)")
    g.add_argument("--name", default="", help="평가 세트 이름(기본 koocr[_sN])")
    s = sp.add_parser("score"); s.add_argument("--tag", required=True); s.add_argument("--set", default="koocr")
    s.add_argument("--python", default="data/koocr/.venv/bin/python", help="채점기 requirements 가 설치된 파이썬")
    e = sp.add_parser("exclude"); e.add_argument("--out", default="data/koocr_exclude.txt")
    a = ap.parse_args()
    root = Path(a.root)
    if a.cmd == "gt":
        build_gt(root, a.per_slice, a.slices, a.name)
    elif a.cmd == "score":
        score(a.tag, a.set, a.python, root)
    else:
        exclude(root, Path(a.out))


if __name__ == "__main__":
    main()
