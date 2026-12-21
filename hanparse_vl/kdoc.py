"""KDoc-OCRBench-V2 하네스: 쪽 그림 만들기 → (vllm_run 실행) → olmOCR-Bench 제출 폴더 → 공식 채점 (D-049).

  # 벤치마크 받기(평가 전용, 학습 금지): huggingface.co/datasets/ONTHEIT/KDoc-OCRBench-V2 → data/kdoc
  python -m hanparse_vl.kdoc [--root data/kdoc] setup [--python 3.12] [--force]   → 채점기 환경 data/kdoc/.venv
  python -m hanparse_vl.kdoc gt [--per-cat 15] [--dpi 200]                   → data/bench/gt_kdoc[_c15].json (--set kdoc[_c15])
  python -m hanparse_vl.vllm_run --model <합친 모델 폴더> --tag <이름> --set kdoc_c15 --prompt v4 --retry-loops 1.05
  python -m hanparse_vl.kdoc score --model vllm --tag <이름> --set kdoc_c15 [--exclude data/kdoc_overlap.tsv]
  python -m hanparse_vl.kdoc overlap --raw data/raw_mois data/raw_asm --out data/kdoc_overlap.tsv   → 학습 원천과 겹치는 쪽

- 벤치마크는 olmOCR-Bench 형식이다: 한 쪽짜리 PDF 849개와 단위 시험 세 파일(text_present · tables ·
  header_footer_tests). 채점기는 olmocr 의 `olmocr.bench.benchmark` 를 그대로 쓴다(OLMOCR_REF 커밋에 고정). 점수는 시험
  파일별 통과율과 그 평균(채점기가 PDF 마다 더하는 baseline 시험 포함, 카드의 Overall 과 같은 계산)이다.
- 채점기는 폴더 안의 *.jsonl 을 모두 시험으로 읽고(categories.jsonl 이 있으면 멈춘다), 출력이 하나라도 없는 PDF 가 있으면
  그 후보를 0점으로 둔다. 그래서 세트마다 따로 채점 폴더(<root>/score/<세트>__<실행기>__<태그>)를 만들어 그 세트의 PDF·시험만
  넣는다. 표본 세트(--per-cat)는 표본 기준 참고치다.
- 제출 글: KoOCR 과 같다(koocr.submission_text) — 지어낸 설명 `<desc>` 를 빼고, 그림 블록 표시는 벗겨 안의 글자만 남기고,
  줄인 표는 닫는 태그를 되돌린다. 머리글·바닥글은 지우지 않는다: 우리 지시문은 보이는 글자를 모두 옮기므로 Header/Footer
  시험(머리말·쪽 번호가 출력 앞뒤 300자에 없어야 통과)에서 손해를 보지만, 모델 출력 그대로를 잰다.
- 쪽 그림: PDF 를 --dpi(기본 200)로 그리고 화소가 --max-pixels(기본 4,000,000, 공개 평가 설정과 같은 상한)를 넘으면 줄인다.
- 이 벤치마크는 평가 전용이다. PDF·시험 글을 학습에 쓰지 않는다. 공개 레포에는 점수만 적는다.
"""
from __future__ import annotations

import argparse, hashlib, json, re, shutil, subprocess, sys
from pathlib import Path

from .bench import BL, gt_file, pred_dir
from .koocr import _must, _run_group, submission_text

ROOT = Path("data/kdoc")
TEST_FILES = ("text_present.jsonl", "tables.jsonl", "header_footer_tests.jsonl")
# 카드의 열 이름(시험 파일 → 열). baseline 은 채점기가 PDF 마다 더하는 기본 시험이다.
COLUMNS = {"baseline": "baseline", "header_footer_tests.jsonl": "header_footer",
           "text_present.jsonl": "long_text", "tables.jsonl": "table"}
OLMOCR_REF = "f7cfe4c220"   # allenai/olmocr main, 2026-03-25
OLMOCR_PKG = f"olmocr[bench] @ git+https://github.com/allenai/olmocr@{OLMOCR_REF}"
EXTRA_PKGS = ["numpy"]   # 채점기(bench/utils.py)가 쓰지만 olmocr 가 의존성으로 적지 않았다
IMPORT_CHECK = "import olmocr.bench.benchmark"
METHOD = "hanparse"
MAX_PIXELS = 4_000_000


def _pdfs(root: Path) -> list[str]:
    pdfs = sorted(p.name for p in (root / "pdfs").glob("*.pdf"))
    if not pdfs:
        raise SystemExit(f"{root / 'pdfs'} 에 PDF 가 없다. 벤치마크를 {root} 에 먼저 받는다.")
    return pdfs


def _categories(root: Path) -> dict[str, str]:
    p = root / "categories.jsonl"
    if not p.exists():
        return {}
    return {r["pdf"]: r.get("category", "") for l in open(p, encoding="utf-8") if l.strip() for r in [json.loads(l)]}


def page_id(pdf: str) -> str:
    """예측 파일 이름(<id>.md)으로 쓸 id: PDF 이름에서 .pdf 를 뗀다(평평한 폴더라 / 는 없다)."""
    return pdf[:-4] if pdf.lower().endswith(".pdf") else pdf


def pick(pdfs: list[str], cats: dict[str, str], per_cat: int) -> list[str]:
    """분류마다 per_cat 개를 이름 해시 순서로 고른다(늘 같은 표본). per_cat 0 이면 전부."""
    if not per_cat:
        return list(pdfs)
    seen: dict[str, int] = {}
    out = []
    for p in sorted(pdfs, key=lambda x: hashlib.sha1(x.encode()).hexdigest()):
        c = cats.get(p, "")
        if seen.get(c, 0) < per_cat:
            out.append(p); seen[c] = seen.get(c, 0) + 1
    return sorted(out)


def render(pdf: Path, out: Path, dpi: int, max_pixels: int) -> tuple[int, int]:
    import pypdfium2 as pdfium
    doc = pdfium.PdfDocument(str(pdf))
    try:
        if len(doc) != 1:
            raise SystemExit(f"{pdf.name}: 쪽이 {len(doc)}개다(한 쪽짜리여야 한다)")
        im = doc[0].render(scale=dpi / 72).to_pil().convert("RGB")
    finally:
        doc.close()
    w, h = im.size
    if w * h > max_pixels:
        k = (max_pixels / (w * h)) ** 0.5
        im = im.resize((max(1, int(w * k)), max(1, int(h * k))))
    out.parent.mkdir(parents=True, exist_ok=True)
    im.save(out)
    return im.size


def build_gt(root: Path, per_cat: int, dpi: int, max_pixels: int, name: str = "") -> str:
    cats = _categories(root)
    chosen = pick(_pdfs(root), cats, per_cat)
    name = name or (f"kdoc_c{per_cat}" if per_cat else "kdoc")
    img_dir = root / "images" / f"dpi{dpi}_px{max_pixels}"
    gt = []
    for pdf in chosen:
        img = img_dir / f"{page_id(pdf)}.png"
        if not img.exists():
            render(root / "pdfs" / pdf, img, dpi, max_pixels)
        gt.append({"id": page_id(pdf), "pdf": pdf, "image": str(img.resolve()), "image_area": 0.0,
                   "kind": cats.get(pdf, ""), "elements": []})
    BL.mkdir(parents=True, exist_ok=True)
    json.dump(gt, open(gt_file(name), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    counts: dict[str, int] = {}
    for g in gt:
        counts[g["kind"]] = counts.get(g["kind"], 0) + 1
    print(f"{name}: {len(gt)} pages {counts} → {gt_file(name)}")
    return name


def _link(src: Path, dst: Path) -> None:
    try:
        dst.symlink_to(src.resolve())
    except OSError:   # 링크를 못 만드는 파일 체계(일부 Windows 마운트)면 복사
        shutil.copyfile(src, dst)


def build_score_dir(root: Path, gt: list[dict], pdir: Path, out: Path, drop: set[str] = frozenset()) -> tuple[int, list[str]]:
    """채점 폴더: pdfs/(세트의 PDF), 세트 PDF 의 시험만 거른 시험 파일 셋, 후보 폴더 hanparse/<이름>_pg1_repeat1.md.
    예측이 없는 쪽 목록을 돌려준다(하나라도 있으면 채점기가 0점을 주므로 부르는 쪽이 멈춘다)."""
    if out.exists():
        shutil.rmtree(out)
    (out / "pdfs").mkdir(parents=True)
    (out / METHOD).mkdir()
    keep, missing = set(), []
    for g in gt:
        if g["pdf"] in drop:
            continue
        p = pdir / f"{g['id']}.md"
        if not p.exists():
            missing.append(g["id"]); continue
        keep.add(g["pdf"])
        _link(root / "pdfs" / g["pdf"], out / "pdfs" / g["pdf"])
        (out / METHOD / f"{g['id']}_pg1_repeat1.md").write_text(submission_text(p.read_text(encoding="utf-8")),
                                                                 encoding="utf-8")
    for f in TEST_FILES:
        src = root / f
        if not src.exists():
            raise SystemExit(f"{src} 가 없다")
        with open(src, encoding="utf-8") as fi, open(out / f, "w", encoding="utf-8") as fo:
            for l in fi:
                if l.strip() and json.loads(l)["pdf"] in keep:
                    fo.write(l if l.endswith("\n") else l + "\n")
    return len(keep), missing


RATE = re.compile(r"^\s+(\S+)\s*:\s*([\d.]+)% \((\d+)/(\d+) tests\)\s*$")
AVG = re.compile(rf"^{METHOD}\s*:\s*Average Score:\s*([\d.]+)%(?:\s*±\s*([\d.]+)%)?")


def parse_result(text: str) -> dict:
    """채점기 최종 요약에서 시험 파일별 통과율과 평균을 읽는다(백분율)."""
    res: dict = {}
    for line in text.splitlines():
        m = AVG.match(line)
        if m:
            res["overall"] = float(m.group(1))
            if m.group(2):
                res["ci_half"] = float(m.group(2))
            continue
        m = RATE.match(line)
        if m and m.group(1) in COLUMNS:
            res[COLUMNS[m.group(1)]] = float(m.group(2))
            res[f"n_{COLUMNS[m.group(1)]}"] = int(m.group(4))
    return res


def _read_drop(path: str | None) -> set[str]:
    if not path:
        return set()
    out = set()
    for l in open(path, encoding="utf-8"):
        if l.strip():
            pdf = l.split("\t")[0].strip()
            out.add(pdf if pdf.lower().endswith(".pdf") else pdf + ".pdf")
    return out


def score(tag: str, gset: str, python: str, root: Path, model: str = "vllm", timeout: float = 3600,
          bootstrap: int = 1000, exclude: str | None = None, report: bool = False) -> None:
    py = Path(python)
    if not py.exists() and not shutil.which(python):
        raise SystemExit(f"채점기 파이썬이 없다: {python}\n먼저 `python -m hanparse_vl.kdoc setup` 으로 환경을 만든다.")
    env_py = str(py.absolute()) if py.exists() else shutil.which(python)
    gt = json.load(open(gt_file(gset), encoding="utf-8"))
    pdir = pred_dir(model, tag)
    runs = [("", set())]
    if exclude:
        runs.append(("_clean", _read_drop(exclude) & {g["pdf"] for g in gt}))
    for suffix, drop in runs:
        if suffix and not drop:
            print(f"[겹침 제외] {exclude} 의 쪽이 이 세트에 없다 — 공식 점수와 같다")
            continue
        sdir = root / "score" / f"{gset}{suffix}__{model.replace(':', '_')}__{tag}"
        n, missing = build_score_dir(root, gt, pdir, sdir, drop)
        if missing:
            raise SystemExit(f"예측이 없는 쪽 {len(missing)}개(예: {missing[:3]}) — vllm_run 을 마저 돌린다"
                             f"(빠진 쪽이 있으면 채점기는 0점을 준다)")
        cmd = [env_py, "-m", "olmocr.bench.benchmark", "--dir", str(sdir.resolve()),
               "--bootstrap_samples", str(bootstrap), "--confidence_level", "0.95",
               "--output_failed", str((sdir / "failed_tests.jsonl").resolve())]
        if report:
            cmd += ["--test_report", str((sdir / "report.html").resolve())]
        run = _run_group(cmd, timeout, "olmocr.bench.benchmark")
        if run.returncode:
            raise SystemExit(f"채점 실패(종료 {run.returncode}):\n{(run.stderr or run.stdout)[-2000:]}")
        res = {"set": gset + suffix, "pages": n, "dropped": len(drop), **parse_result(run.stdout)}
        if "overall" not in res:
            raise SystemExit(f"채점 결과를 읽지 못했다:\n{run.stdout[-2000:]}")
        (pdir / f"_kdoc_{gset}{suffix}.txt").write_text(run.stdout, encoding="utf-8")
        (pdir / f"_kdoc_{gset}{suffix}.json").write_text(json.dumps(res, ensure_ascii=False, indent=1) + "\n")
        label = "학습 원천과 겹친 쪽 제외" if suffix else "공식"
        print(f"[{label}] {json.dumps(res, ensure_ascii=False)}")


def setup(root: Path, python: str, force: bool) -> None:
    """채점기 환경(<root>/.venv)에 olmocr[bench](OLMOCR_REF 고정)를 설치한다. 이미 쓸 수 있으면 그대로 둔다."""
    venv = root / ".venv"
    py = venv / "bin" / "python"

    def ok() -> bool:
        try:
            return subprocess.run([str(py), "-c", IMPORT_CHECK], capture_output=True, timeout=300).returncode == 0
        except (OSError, subprocess.TimeoutExpired):
            return False

    if py.exists() and not force and ok():
        print(f"ready: {py}")
        return
    root.mkdir(parents=True, exist_ok=True)
    if venv.is_symlink():
        venv.unlink()
    elif venv.exists():
        if not (venv / "pyvenv.cfg").exists():   # 가상환경이 아닌 폴더는 지우지 않는다(--root 를 잘못 준 경우)
            raise SystemExit(f"{venv} 가 가상환경이 아니다(pyvenv.cfg 없음) — 지우지 않는다. --root 를 확인한다.")
        shutil.rmtree(venv)
    uv = shutil.which("uv")
    if uv:
        _must([uv, "venv", "--python", python, str(venv)], "uv venv")
        _must([uv, "pip", "install", "--python", str(py), OLMOCR_PKG, *EXTRA_PKGS], "uv pip install olmocr[bench]")
    else:
        _must([sys.executable, "-m", "venv", str(venv)], "venv 만들기")
        _must([str(py), "-m", "pip", "install", OLMOCR_PKG, *EXTRA_PKGS], "pip install olmocr[bench]")
    if not ok():
        raise SystemExit(f"설치 뒤 가져오기 검사 실패: {py} -c \"{IMPORT_CHECK}\"")
    print(f"ok: {py} (olmocr {OLMOCR_REF})")


def present_texts(root: Path, min_len: int) -> dict[str, list[str]]:
    """PDF 마다 text_present 시험 문장(canon, min_len 자 이상)."""
    from .bench import canon
    out: dict[str, list[str]] = {}
    for l in open(root / "text_present.jsonl", encoding="utf-8"):
        if not l.strip():
            continue
        r = json.loads(l)
        c = canon(r.get("text", ""))
        if len(c) >= min_len:
            out.setdefault(r["pdf"], []).append(c)
    return out


def overlap(root: Path, raws: list[str], min_len: int, threshold: float, out: Path | None) -> None:
    """학습 원천(HWPX 문서 폴더)에 벤치마크 쪽의 문장이 통째로 든 비율이 threshold 이상이면 겹침이다(koocr overlap 과 같은 방식).
    결과(PDF, 문서 폴더, 일치율)를 score --exclude 로 주면 그 쪽을 뺀 점수를 함께 낸다."""
    from .align import hwp_blocks
    from .bench import canon
    pages = present_texts(root, min_len)
    hits, n = [], 0
    for raw in raws:
        for d in sorted(p for p in Path(raw).iterdir() if (p / "doc.hwpx").exists()):
            try:
                text = canon("".join(b["text"] for b in hwp_blocks(d / "doc.hwpx")))
            except Exception as e:  # 읽기 실패한 문서는 건너뛴다
                print(f"skip {d}: {type(e).__name__}", file=sys.stderr)
                continue
            n += 1
            for pdf, sents in pages.items():
                r = sum(s in text for s in sents) / len(sents)
                if r >= threshold:
                    hits.append((pdf, str(d), round(r, 3)))
    lines = ["\t".join(map(str, h)) for h in hits]
    if out:
        out.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
    print("\n".join(lines))
    print(f"{len(pages)} benchmark pages vs {n} docs: {len(hits)} hits ({len({h[0] for h in hits})} pages)", file=sys.stderr)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=str(ROOT))
    sp = ap.add_subparsers(dest="cmd", required=True)
    g = sp.add_parser("gt"); g.add_argument("--per-cat", type=int, default=0, help="분류마다 이만큼(0 = 849쪽 전부)")
    g.add_argument("--dpi", type=int, default=200); g.add_argument("--max-pixels", type=int, default=MAX_PIXELS)
    g.add_argument("--name", default="", help="평가 세트 이름(기본 kdoc[_cN])")
    s = sp.add_parser("score"); s.add_argument("--tag", required=True); s.add_argument("--set", default="kdoc")
    s.add_argument("--model", default="vllm", help="예측 폴더의 실행기 이름(vllm_run → vllm, mlx_run → mlx)")
    s.add_argument("--python", help="olmocr[bench] 가 설치된 파이썬(기본 <root>/.venv/bin/python)")
    s.add_argument("--timeout", type=float, default=3600); s.add_argument("--bootstrap", type=int, default=1000)
    s.add_argument("--exclude", help="overlap 결과 파일: 그 쪽을 뺀 점수(_clean)도 낸다")
    s.add_argument("--report", action="store_true", help="채점 폴더에 HTML 보고서(report.html)도 만든다")
    st = sp.add_parser("setup"); st.add_argument("--python", default="3.12", help="venv 파이썬 버전")
    st.add_argument("--force", action="store_true", help="이미 있어도 다시 만든다")
    o = sp.add_parser("overlap"); o.add_argument("--raw", nargs="+", required=True)
    o.add_argument("--min-len", type=int, default=15); o.add_argument("--threshold", type=float, default=0.5)
    o.add_argument("--out")
    a = ap.parse_args()
    root = Path(a.root)
    if a.cmd == "gt":
        build_gt(root, a.per_cat, a.dpi, a.max_pixels, a.name)
    elif a.cmd == "score":
        score(a.tag, a.set, a.python or str(root / ".venv" / "bin" / "python"), root, a.model, a.timeout, a.bootstrap, a.exclude, a.report)
    elif a.cmd == "setup":
        setup(root, a.python, a.force)
    else:
        overlap(root, a.raw, a.min_len, a.threshold, Path(a.out) if a.out else None)


if __name__ == "__main__":
    main()
