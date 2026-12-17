"""KoOCR-Bench v2 하네스: 평가 세트 만들기 → (mlx_run 실행) → 제출 파일 변환 → 공식 채점 (D-014).

  # 벤치마크 받기(평가 전용, 학습 금지): huggingface.co/datasets/schift-io/koocr-bench-v2 → data/koocr
  uv run python -m hanparse_vl.koocr [--root data/koocr] setup [--python 3.13] [--force]   → 채점기 환경 data/koocr/.venv 만들기
  uv run python -m hanparse_vl.koocr gt [--per-slice 5]               → data/bench/gt_koocr[_s5].json (--set koocr[_s5])
  uv run python -m hanparse_vl.koocr gt --slices tables kostat_wide accounting_table --name koocr_tab   → 표 분야만
  uv run --extra mlx python -m hanparse_vl.mlx_run ... --set koocr_s5 --tag <이름>
  uv run python -m hanparse_vl.koocr score --tag <이름> --set koocr_s5 [--python data/koocr/.venv/bin/python] [--timeout 3600]
  uv run python -m hanparse_vl.koocr exclude                           → data/koocr_exclude.txt(수집에서 뺄 문서 번호)
  uv run python -m hanparse_vl.koocr overlap --raw data/raw_mois --out data/raw_mois_koocr_overlap.tsv   → 번호 체계가 다른 원천에서 같은 문서 찾기
  python -m hanparse_vl.koocr score --model vllm --tag <이름> --set koocr_s5   → vllm_run 예측 채점

- 제출 텍스트: 우리 출력에서 설명 `<desc>` 를 빼고, 그림 블록 표시는 벗겨 그 안 글자만 남긴다(채점기는 HTML 표만 표로 읽고
  나머지 태그는 지운다).
- 채점은 벤치마크의 score.sh(v1.3r 채점기)와 종합 v3 가중치(koocr_total_v3.py)를 그대로 쓴다. 표본 실행이면 없는 쪽은
  'missing' 으로 세고 평균에서 빠진다(종합 점수는 표본 기준 참고치).
- 점수는 두 가지를 낸다(D-025): 공식 전체(`_koocr_<세트>.txt`)와, 출처가 AI Hub 인 쪽을 뺀 점수
  (`_koocr_<세트>_noaihub.txt`). 이 프로젝트는 AI Hub 자료를 쓰지 않으므로, 벤치마크 안에 든 그 쪽(손글씨 분야 일부)을 뺀
  점수를 함께 기록한다. 뺀 쪽은 표본의 없는 쪽처럼 'missing' 으로 세여 평균에서 빠진다.
- 이 벤치마크는 평가 전용이다. 쪽 이미지·정답을 학습에 쓰지 않고, 같은 원문서가 수집에 섞이지 않게 문서 번호를 뺀다.
"""
from __future__ import annotations

import argparse, contextlib, hashlib, json, os, re, shutil, signal, subprocess, sys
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


AIHUB = re.compile(r"^aihub", re.I)


def third_party_ids(root: Path) -> set[str]:
    """manifest 의 source 가 AI Hub 인 쪽 id."""
    return {r["id"] for l in open(root / "manifest.jsonl") for r in [json.loads(l)] if AIHUB.match(str(r.get("source", "")))}


def _run_group(cmd: list[str], timeout: float, what: str, **kw) -> subprocess.CompletedProcess:
    """새 프로세스 그룹으로 실행하고, 시간이 넘으면 그룹째 끝낸다(채점기는 여러 프로세스로 돈다 — 자식이 남지 않게)."""
    inp = kw.pop("input", None)
    p = subprocess.Popen(cmd, stdin=subprocess.PIPE if inp is not None else subprocess.DEVNULL, stdout=subprocess.PIPE,
                         stderr=subprocess.PIPE, text=True, start_new_session=True, **kw)
    try:
        out, err = p.communicate(inp, timeout=timeout)
    except BaseException as e:   # 시간 초과·Ctrl+C 모두 그룹째 끝낸다(새 세션이라 터미널 신호가 닿지 않는다)
        with contextlib.suppress(ProcessLookupError, PermissionError):
            os.killpg(p.pid, signal.SIGKILL)
        try:
            p.communicate(timeout=10)
        except subprocess.TimeoutExpired:   # 그룹 밖으로 나간 자식이 파이프를 쥐고 있으면 더 기다리지 않는다
            for f in (p.stdin, p.stdout, p.stderr):
                if f:
                    with contextlib.suppress(OSError):
                        f.close()
            with contextlib.suppress(subprocess.TimeoutExpired):
                p.wait(timeout=5)
        if isinstance(e, subprocess.TimeoutExpired):
            raise SystemExit(f"{what} timeout after {timeout}s (--timeout 으로 늘릴 수 있다)") from None
        raise
    return subprocess.CompletedProcess(cmd, p.returncode, out, err)


def _run_scorer(tag: str, sub: Path, dump: Path, env_py: str, root: Path, timeout: float = 3600) -> str:
    run = _run_group(["bash", str(root / "score.sh"), f"{tag}={sub.resolve()}"], timeout, "score.sh",
                     env={"PATH": "/usr/bin:/bin", "PYTHON": env_py, "DUMP": str(dump.resolve())})
    if run.returncode:
        raise SystemExit(f"score.sh failed:\n{run.stderr[-2000:]}")
    out = run.stdout
    tot = _run_group([env_py, str((root / "scorer" / "koocr_total_v3.py").resolve())], timeout, "koocr_total_v3.py",
                     input=out)
    # 일부 분야만 고른 세트(표 분야만 등)는 종합 점수를 못 낸다: 분야별 점수는 그대로 남긴다
    total = tot.stdout if tot.returncode == 0 else f"(total skipped: {tot.stderr.strip().splitlines()[-1:]})\n"
    return out + "\n" + total


def score(tag: str, gset: str, python: str, root: Path, timeout: float = 3600, model: str = "mlx") -> None:
    if not Path(python).exists() and not shutil.which(python):
        raise SystemExit(f"채점기 파이썬이 없다: {python}\n먼저 `python -m hanparse_vl.koocr setup` 으로 환경을 만든다.")
    gt = json.load(open(gt_file(gset)))
    pdir = pred_dir(model, tag)
    skip = third_party_ids(root)
    # resolve() 는 venv 링크를 풀어 버린다. PATH 로 찾은 이름은 절대경로로(score.sh 는 PATH=/usr/bin:/bin 으로 돈다)
    env_py = str(Path(python).absolute()) if Path(python).exists() else (shutil.which(python) or python)
    for suffix, drop in (("", set()), ("_noaihub", skip)):
        sub = pdir / f"_koocr_{gset}{suffix}.jsonl"
        n = 0
        with open(sub, "w") as f:
            for g in gt:
                p = pdir / f"{g['id']}.md"
                if p.exists() and g["kid"] not in drop:
                    f.write(json.dumps({"id": g["kid"], "text": submission_text(p.read_text())}, ensure_ascii=False) + "\n")
                    n += 1
        if suffix and n == sum(1 for g in gt if (pdir / f"{g['id']}.md").exists()):
            sub.unlink()   # 뺄 쪽이 없으면 공식 점수와 같다
            continue
        text = _run_scorer(tag, sub, pdir / f"_koocr_{gset}{suffix}.pages.jsonl", env_py, root, timeout)
        (pdir / f"_koocr_{gset}{suffix}.txt").write_text(text)
        label = "AI Hub 출처 쪽 제외" if suffix else "공식 전체"
        print(f"[{label}] submitted {n}/{len(gt)} pages\n{text}")


IMPORT_CHECK = "import rapidfuzz, apted, lxml, bs4, numpy"


def _imports_ok(py: Path) -> bool:
    try:
        return subprocess.run([str(py), "-c", IMPORT_CHECK], capture_output=True, timeout=120).returncode == 0
    except (OSError, subprocess.TimeoutExpired):
        return False


def _must(cmd: list[str], what: str) -> None:
    try:
        r = subprocess.run(cmd, capture_output=True, text=True)
    except OSError as e:
        raise SystemExit(f"{what} 실패: {e}")
    if r.returncode:
        raise SystemExit(f"{what} 실패(종료 {r.returncode}):\n{(r.stderr or r.stdout)[-2000:]}")


def setup(root: Path, python: str, force: bool) -> None:
    """채점기 환경(<root>/.venv)을 만들고 requirements.txt 를 설치한다. 이미 쓸 수 있으면 그대로 둔다."""
    venv = root / ".venv"
    py = venv / "bin" / "python"
    req = root / "requirements.txt"
    if py.exists() and not force and _imports_ok(py):
        print(f"ready: {py}")
        return
    if not req.exists():
        raise SystemExit(f"{req} 가 없다. 벤치마크를 {root} 에 먼저 받는다.")
    if venv.is_symlink():
        venv.unlink()
    elif venv.exists():
        if not (venv / "pyvenv.cfg").exists():   # 가상환경이 아닌 폴더는 지우지 않는다(--root 를 잘못 준 경우)
            raise SystemExit(f"{venv} 가 가상환경이 아니다(pyvenv.cfg 없음) — 지우지 않는다. --root 를 확인한다.")
        shutil.rmtree(venv)
    uv = shutil.which("uv")
    if uv:
        _must([uv, "venv", "--python", python, str(venv)], "uv venv")
        _must([uv, "pip", "install", "--python", str(py), "-r", str(req)], "uv pip install")
    else:
        _must([sys.executable, "-m", "venv", str(venv)], "venv 만들기")
        _must([str(py), "-m", "pip", "install", "-r", str(req)], "pip install")
    if not _imports_ok(py):
        raise SystemExit(f"설치 뒤 가져오기 검사 실패: {py} -c \"{IMPORT_CHECK}\"")
    print(f"ok: {py}")


def exclude(root: Path, out: Path) -> None:
    """벤치마크 쪽의 원문서 번호(9자리)를 모아, 수집에서 빼도록 적는다."""
    ids = sorted({m.group(1) for l in open(root / "manifest.jsonl")
                  for m in [re.search(r"(\d{9})", json.loads(l)["id"])] if m})
    out.write_text("\n".join(ids) + "\n")
    print(f"{len(ids)} ids → {out}")


def _truth_cells(t: dict) -> list[str]:
    out = []
    if t.get("type") == "table_grid":
        for row in t.get("rows", []):
            out += [c.get("text", "") for c in row if isinstance(c, dict)]
    for k in ("elements", "blocks"):
        for e in t.get(k, []) or []:
            if isinstance(e, dict) and isinstance(e.get("text"), str):
                out.append(e["text"])
    return out


def overlap(root: Path, raws: list[str], slices: list[str], min_len: int, threshold: float, out: Path | None) -> None:
    """번호 체계가 다른 원천(행정안전부 등)에서 벤치마크와 같은 문서를 글로 찾는다(D-037).
    벤치마크 정답의 긴 칸 글(canon, min_len 자 이상)이 받은 HWPX 글에 통째로 든 비율이 threshold 이상이면 겹침이다.
    결과(벤치마크 id, 문서 폴더, 일치율)의 문서는 학습에서 뺀다."""
    from .align import hwp_blocks
    from .bench import canon
    pages = []
    for l in open(root / "manifest.jsonl", encoding="utf-8"):
        r = json.loads(l)
        if r["slice"] in slices:
            cells = [c for c in {canon(x) for x in _truth_cells(r["truth"])} if len(c) >= min_len]
            if cells:
                pages.append((r["id"], cells))
    hits, n = [], 0
    for raw in raws:
        for d in sorted(p for p in Path(raw).iterdir() if (p / "meta.json").exists() and (p / "doc.hwpx").exists()):
            try:
                text = canon("".join(b["text"] for b in hwp_blocks(d / "doc.hwpx")))
            except Exception as e:  # 읽기 실패한 문서는 건너뛴다
                print(f"skip {d}: {type(e).__name__}", file=sys.stderr)
                continue
            n += 1
            for pid, cells in pages:
                r = sum(c in text for c in cells) / len(cells)
                if r >= threshold:
                    hits.append((pid, str(d), round(r, 3)))
    lines = ["\t".join(map(str, h)) for h in hits]
    if out:
        out.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
    print("\n".join(lines))
    print(f"{len(pages)} benchmark pages vs {n} docs: {len(hits)} hits ({len({h[1] for h in hits})} docs)", file=sys.stderr)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=str(ROOT))
    sp = ap.add_subparsers(dest="cmd", required=True)
    g = sp.add_parser("gt"); g.add_argument("--per-slice", type=int, default=0)
    g.add_argument("--slices", nargs="*", help="이 분야만(예: tables kostat_wide accounting_table)")
    g.add_argument("--name", default="", help="평가 세트 이름(기본 koocr[_sN])")
    s = sp.add_parser("score"); s.add_argument("--tag", required=True); s.add_argument("--set", default="koocr")
    s.add_argument("--python", default="data/koocr/.venv/bin/python", help="채점기 requirements 가 설치된 파이썬")
    s.add_argument("--timeout", type=float, default=3600, help="채점기 한 번의 제한 시간(초)")
    s.add_argument("--model", default="mlx", help="예측 폴더의 실행기 이름(mlx_run → mlx, vllm_run → vllm)")
    st = sp.add_parser("setup"); st.add_argument("--python", default="3.13", help="venv 파이썬 버전")
    st.add_argument("--force", action="store_true", help="이미 있어도 다시 만든다")
    e = sp.add_parser("exclude"); e.add_argument("--out", default="data/koocr_exclude.txt")
    o = sp.add_parser("overlap"); o.add_argument("--raw", nargs="+", required=True)
    o.add_argument("--slices", nargs="*", default=["tables"]); o.add_argument("--min-len", type=int, default=10)
    o.add_argument("--threshold", type=float, default=0.5); o.add_argument("--out")
    a = ap.parse_args()
    root = Path(a.root)
    if a.cmd == "gt":
        build_gt(root, a.per_slice, a.slices, a.name)
    elif a.cmd == "score":
        score(a.tag, a.set, a.python, root, a.timeout, a.model)
    elif a.cmd == "setup":
        setup(root, a.python, a.force)
    elif a.cmd == "overlap":
        overlap(root, a.raw, a.slices, a.min_len, a.threshold, Path(a.out) if a.out else None)
    else:
        exclude(root, Path(a.out))


if __name__ == "__main__":
    main()
