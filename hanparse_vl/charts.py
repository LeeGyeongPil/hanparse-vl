"""공공 통계 표로 한국어 차트를 그려 '차트 → 표' 학습·평가 데이터를 만든다 (D-012, D-012a).

  uv run --with matplotlib python -m hanparse_vl.charts [--ds data/ds] [--out data/charts] [--synth 1200]
  uv run --with matplotlib python -m hanparse_vl.charts --eval-name chart2 --per-table 8 --eval-synth 60   (평가 세트만 크게)
  uv run --with matplotlib python -m hanparse_vl.charts --kind pie --synth 200 --val-synth 20 --out data/charts_pie  (원그래프만 더, D-024)
  uv run --with matplotlib python -m hanparse_vl.charts --kind group,line,stack,pie --tag c3_ --real-frac 0.5 \
      --no-labels-frac 0.5 --synth 1200 --val-synth 40 --out data/charts3   (약한 종류 보강, D-031)

- 원천: dataset.py 쪽 데이터의 실제 데이터 표(HWPX, 공공누리 0·1유형 보도자료). 병합 칸을 펼쳐 격자로 만들고,
  머리 행(1~2줄)과 첫 열(범주) 아래가 모두 숫자인 열을 계열로 쓴다(뒤집은 표도 시도).
- 분할은 원래 문서 분할을 따른다. 평가(test) 차트는 실제 수치 그대로, 학습 차트는 실제 표 + 값 흔들기 +
  한국어 범주 어휘로 만든 합성 표(--synth 개)로 늘린다.
- 차트 종류: 세로·가로 막대, 묶은 막대, 누적 막대, 꺾은선, 원. 글꼴·색·크기·값 표시·격자·범례 위치를 무작위로
  (차트 id 해시 시드라 다시 만들어도 같다).
- 정답 형식: `<figure>\\n제목\\n<table>…</table>\\n</figure>` + `<desc>수치 설명</desc>` — 첫 행은 [구분, 계열…], 이후 [범주, 값…].
- 출력: <out>/{train,val,test}.jsonl, <out>/img/<id>.png, 평가 세트 data/bench/gt_chart.json(--set chart)
"""
from __future__ import annotations

import argparse, hashlib, html, json, random, re
from pathlib import Path

NUM = re.compile(r"[-+△▲▼]?\d[\d,]*(?:\.\d+)?")
SUFFIX = re.compile(r"\d\s*(%p|%|원|명|건|개소|개|억원|조원|만원|천원|억|조|만|천|배|톤|포인트|곳|가구|호|회|점|시간|분|㎡|ha|km|kg)\s*$")
UNIT = re.compile(r"[\d.,\s%()△▲▼+\-~]|%p|원|명|건|개소|개|억|조|만|천|배|톤|포인트|곳|가구|호|회|년|월|일|시간|분|㎡|ha|km|kg|t|p")
FONTS = ["Apple SD Gothic Neo", "AppleGothic", "AppleMyungjo", "Noto Sans Korean", "Pretendard", "NanumGothic", "Noto Sans CJK KR"]
PALETTES = [
    ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#6a4ce2"],
    ["#1f4e79", "#2e75b6", "#9dc3e6", "#c55a11", "#f4b183", "#7f7f7f"],
    ["#4472c4", "#ed7d31", "#a5a5a5", "#ffc000", "#5b9bd5", "#70ad47"],
    ["#003f5c", "#58508d", "#bc5090", "#ff6361", "#ffa600", "#2f4b7c"],
    ["#2d6a4f", "#40916c", "#74c69d", "#b7e4c7", "#e9c46a", "#e76f51"],
]
VOCAB = {
    "지역": ["서울", "부산", "대구", "인천", "광주", "대전", "울산", "세종", "경기", "강원", "충북", "충남", "전북", "전남", "경북", "경남", "제주"],
    "연도": [f"{y}년" for y in range(2015, 2027)],
    "월": [f"{m}월" for m in range(1, 13)],
    "분기": ["1분기", "2분기", "3분기", "4분기"],
    "연령대": ["20대 이하", "30대", "40대", "50대", "60대", "70대 이상"],
    "업종": ["제조업", "건설업", "도소매업", "숙박음식업", "정보통신업", "금융보험업", "보건복지업", "교육서비스업"],
    "품목": ["반도체", "자동차", "석유제품", "선박", "일반기계", "철강", "디스플레이", "무선통신", "화장품", "농수산식품"],
    "기관": ["중앙부처", "지방자치단체", "공기업", "준정부기관", "기타공공기관"],
}
SERIES_VOCAB = ["전체", "남성", "여성", "수출", "수입", "전년", "금년", "목표", "실적", "계획", "증감", "예산", "집행",
                "신청", "선정", "건수", "금액", "인원", "비율"]
UNITS = ["", "(명)", "(건)", "(억원)", "(%)", "(천톤)", "(개소)", "(조원)", "(만명)"]


# ---------------- 표 → 차트 데이터 ----------------
def num(s: str) -> float | None:
    """칸 글자를 숫자로. 숫자 외 글자가 많으면(설명 칸) None."""
    m = NUM.search(s)
    if not m or len(UNIT.sub("", s)) > 2:
        return None
    t = m.group(0)
    neg = t[0] in "-△▼"
    try:
        v = float(t.lstrip("-+△▲▼").replace(",", ""))
    except ValueError:
        return None
    return -v if neg else v


def grid(e: dict) -> list[list[str]]:
    """병합 칸을 펼친 격자(칸 글자는 공백 정리)."""
    g = [[""] * e["cols"] for _ in range(e["rows"])]
    for c in e["cells"]:
        for i in range(c["r"], min(c["r"] + c["rs"], e["rows"])):
            for j in range(c["c"], min(c["c"] + c["cs"], e["cols"])):
                g[i][j] = " ".join(c["text"].split())
    return g


def _from_grid(g: list[list[str]]) -> dict | None:
    R, C = len(g), len(g[0]) if g else 0
    if R < 2 or C < 2:
        return None
    h = 0
    while h < R and not any(num(x) is not None for x in g[h][1:]):
        h += 1
    if not 1 <= h <= 2 or h >= R:
        return None
    cats = [r[0] for r in g[h:]]
    if len(cats) < 2 or len(cats) > 15 or not all(cats) or len(set(cats)) != len(cats):
        return None
    series, units = [], []
    for j in range(1, C):
        vals = [num(r[j]) for r in g[h:]]
        if all(v is not None for v in vals):
            name = " ".join(dict.fromkeys(g[i][j] for i in range(h) if g[i][j])) or f"계열{j}"
            series.append([name, vals])
            tails = {SUFFIX.search(r[j]).group(1) if SUFFIX.search(r[j]) else "" for r in g[h:]}
            units.append(tails.pop() if len(tails) == 1 else "")  # 모든 칸이 같은 단위(점·%·명 등)면 설명에 쓴다
    names = [s[0] for s in series]
    if not series or len(set(names)) != len(names):
        return None
    return {"corner": " ".join(dict.fromkeys(g[i][0] for i in range(h) if g[i][0])) or "구분",
            "cats": cats, "series": series, "units": units}


def chart_data(e: dict) -> dict | None:
    """데이터 표에서 차트로 그릴 수 있는 (구분, 범주, 계열) 을 뽑는다. 원래 방향이 안 되면 뒤집어 본다."""
    g = grid(e)
    d = _from_grid(g)
    if d is None:
        d = _from_grid([list(r) for r in zip(*g)])
    return d


TIME = re.compile(r"\d{1,2}:\d{2}")


def same_scale(d: dict, k: int) -> dict | None:
    """한 축에 그릴 수 있게: 가장 큰 값의 1/30 이상인 계열만(최대 k개), 그 계열에서 모두 1/30 미만인 범주는 뺀다
    (막대가 보이지 않는 범주). 일정표(시각 범주)는 차트로 쓰지 않는다."""
    if any(TIME.search(c) for c in d["cats"]):
        return None
    top = max(max(abs(v) for v in s[1]) for s in d["series"]) or 1
    series = [s for s in d["series"] if max(abs(v) for v in s[1]) >= top / 30][:k]
    keep = [i for i in range(len(d["cats"])) if max(abs(s[1][i]) for s in series) >= top / 30]
    if len(keep) < 2:
        return None
    units = d.get("units") or [""] * len(d["series"])
    kept_units = [units[d["series"].index(x)] for x in series]
    return {**d, "cats": [d["cats"][i] for i in keep], "series": [[n, [v[i] for i in keep]] for n, v in series],
            "units": kept_units}


# ---------------- 그리기 ----------------
def fmt(v: float, dec: int) -> str:
    return f"{v:,.{dec}f}"


def decimals(vals: list[float]) -> int:
    return max((len(f"{abs(v):.6f}".rstrip("0").split(".")[1]) for v in vals), default=0)


_USABLE: list[str] | None = None


def usable_fonts() -> list[str]:
    """FONTS 중 설치돼 있고, 차트에 쓰는 글자 크기(7~13pt)·해상도(110~150dpi) 모두에서 글자가 실제로 그려지는 글꼴.
    AppleMyungjo 는 12~18px 근처에서 글꼴 안 비트맵이 비어 있어 글자 없는 차트가 나왔다(D-022)."""
    global _USABLE
    if _USABLE is None:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import numpy as np
        from matplotlib import font_manager

        have = {f.name for f in font_manager.fontManager.ttflist}
        _USABLE = []
        for name in (f for f in FONTS if f in have):
            if all(_draws(plt, np, name, size, dpi) for dpi in (110, 130, 150) for size in range(7, 14)):
                _USABLE.append(name)
    return _USABLE


_CMAPS: dict[str, set[int]] = {}


def covers(name: str, text: str) -> bool:
    """이 글꼴에 text 의 모든 글자(공백 제외)가 있는가. 없으면 빈 네모로 그려져 정답과 어긋난다(예: Pretendard 의 한자)."""
    if name not in _CMAPS:
        from matplotlib import font_manager
        from matplotlib.ft2font import FT2Font

        path = font_manager.findfont(font_manager.FontProperties(family=name), fallback_to_default=False)
        _CMAPS[name] = set(FT2Font(path).get_charmap())
    return all(ord(ch) in _CMAPS[name] for ch in text if not ch.isspace())


def _draws(plt, np, name: str, size: int, dpi: int) -> bool:
    """이 글꼴로 이 크기·해상도에 한글·숫자가 실제로 찍히는가."""
    fig = plt.figure(figsize=(1, 0.4), dpi=dpi)
    try:
        fig.text(0.05, 0.2, "가1", fontsize=size, family=name)
        fig.canvas.draw()
        return bool((np.asarray(fig.canvas.buffer_rgba())[:, :, :3] < 160).any())
    finally:
        plt.close(fig)


def render(spec: dict, path: Path, rng: random.Random, force: str | None = None,
           labels_force: bool | None = None) -> dict:
    """spec(cats, series, title, corner) 을 무작위 양식으로 그리고, 실제로 그린 내용(종류·값 표시 여부)을 돌려준다.
    force: 그 종류를 그릴 수 있으면 그 종류로 그린다(난수 흐름은 그대로라 기존 차트는 바뀌지 않는다).
    labels_force: 값 표시 여부를 정한다(None 이면 무작위, 난수 흐름은 그대로)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    text = "".join([spec.get("title") or "", *map(str, spec["cats"]), *(str(n) for n, _ in spec["series"]), "0123456789,.-%"])
    fonts = [f for f in usable_fonts() if covers(f, text)] or usable_fonts()
    font = rng.choice(fonts or ["sans-serif"])
    plt.rcParams.update({"font.family": font, "axes.unicode_minus": False})
    cats, series = spec["cats"], spec["series"]
    pos = all(v > 0 for s in series for v in s[1])
    kinds = ["bar", "barh", "line"] + (["pie"] if len(series) == 1 and pos and len(cats) <= 8 else [])
    if len(series) > 1:
        kinds += ["group", "group"] + (["stack"] if pos else [])
    kind = rng.choice(kinds)
    if force in kinds:
        kind = force
    if kind in ("bar", "barh", "pie"):
        series = series[:1]
    pal = rng.choice(PALETTES)
    dec = decimals([v for s in series for v in s[1]])
    labels = rng.random() < (0.75 if kind != "pie" else 0.95)
    if labels_force is not None:
        labels = labels_force
    w, h = rng.choice([(6.4, 4.0), (7.2, 4.2), (5.6, 4.2), (8.0, 4.6), (6.0, 5.0)])
    fig, ax = plt.subplots(figsize=(w + 0.25 * max(0, len(cats) - 8), h), dpi=rng.choice([110, 130, 150]))
    x = list(range(len(cats)))
    fs = rng.choice([8, 9, 10])
    rot = 45 if max(len(c) for c in cats) * len(cats) > 40 else 0
    if kind == "pie":
        vals = series[0][1]
        wedges, *_ = ax.pie(vals, labels=cats, colors=(pal * 3)[:len(cats)], startangle=90, counterclock=False,
                            autopct=(lambda p, it=iter(vals): fmt(next(it), dec)) if labels else None,
                            textprops={"fontsize": fs}, wedgeprops={"linewidth": 1.5, "edgecolor": "white"})
        ax.axis("equal")
    elif kind == "line":
        for k, (name, vals) in enumerate(series[:3]):
            ax.plot(x, vals, marker=rng.choice(["o", "s", "^", "D"]), color=pal[k], linewidth=2, label=name)
            if labels:
                for xi, v in zip(x, vals):
                    ax.annotate(fmt(v, dec), (xi, v), textcoords="offset points", xytext=(0, 6), ha="center", fontsize=fs - 1)
        series = series[:3]
        ax.set_xticks(x); ax.set_xticklabels(cats, fontsize=fs, rotation=rot, ha="right" if rot else "center")
    else:
        n = len(series) if kind == "group" else 1
        bw = 0.8 / n
        base = [0.0] * len(cats)
        for k, (name, vals) in enumerate(series):
            off = (k - (n - 1) / 2) * bw if kind == "group" else 0
            xs = [xi + off for xi in x]
            bot = base if kind == "stack" else None
            if kind == "barh":
                bars = ax.barh(xs, vals, height=bw * 0.9, color=pal[k], label=name)
            else:
                bars = ax.bar(xs, vals, width=bw * 0.9, bottom=bot, color=pal[k], label=name)
            if labels:
                ax.bar_label(bars, labels=[fmt(v, dec) for v in vals], fontsize=fs - 1,
                             label_type="center" if kind == "stack" else "edge", padding=2)
            if kind == "stack":
                base = [b + v for b, v in zip(base, vals)]
        if kind == "barh":
            ax.set_yticks(x); ax.set_yticklabels(cats, fontsize=fs); ax.invert_yaxis()
        else:
            ax.set_xticks(x); ax.set_xticklabels(cats, fontsize=fs, rotation=rot, ha="right" if rot else "center")
    if kind != "pie":
        if rng.random() < 0.6:
            ax.grid(axis="x" if kind == "barh" else "y", color="#dddddd", linewidth=0.6)
            ax.set_axisbelow(True)
        for s in ("top", "right"):
            ax.spines[s].set_visible(rng.random() < 0.3)
        ax.tick_params(labelsize=fs)
        if len(series) > 1:
            ax.legend(fontsize=fs, frameon=rng.random() < 0.5, loc=rng.choice(["best", "upper left", "upper right"]))
    if spec.get("title"):
        ax.set_title(spec["title"], fontsize=fs + 3, loc=rng.choice(["left", "center"]))
    fig.tight_layout()
    fig.savefig(path, facecolor="white")
    plt.close(fig)
    return {"kind": kind, "labels": labels, "series": series, "dec": dec}


def target(title: str, corner: str, cats: list, series: list, dec: int) -> str:
    esc = html.escape
    head = "<tr>" + "".join(f"<th>{esc(t)}</th>" for t in [corner] + [s[0] for s in series]) + "</tr>"
    body = "".join("<tr>" + f"<td>{esc(c)}</td>" + "".join(f"<td>{fmt(s[1][i], dec)}</td>" for s in series) + "</tr>"
                   for i, c in enumerate(cats))
    from .describe import describe_data
    desc = describe_data({"cats": cats, "series": series}, title)
    return ("<figure>\n" + (f"{title}\n" if title else "") + f"<table>{head}{body}</table>\n</figure>"
            + f"\n\n<desc>{desc}</desc>")


def synth_spec(rng: random.Random, k: int | None = None) -> dict:
    """한국어 범주 어휘와 그럴듯한 수치로 만든 합성 표. k: 계열 수(None 이면 무작위 1~3)."""
    key = rng.choice(list(VOCAB))
    voc = VOCAB[key]
    n = rng.randint(3, min(len(voc), 12))
    start = rng.randint(0, len(voc) - n) if key in ("연도", "월", "분기", "연령대") else None
    cats = voc[start:start + n] if start is not None else rng.sample(voc, n)
    if k is None:
        k = rng.choice([1, 1, 2, 2, 3])
    names = rng.sample(SERIES_VOCAB, k)
    mag = 10 ** rng.randint(0, 5)
    dec = rng.choice([0, 0, 0, 1, 1, 2]) if mag < 1000 else 0
    series = []
    for nm in names:
        base = rng.uniform(0.2, 1.0) * mag
        vals = [round(max(0.01, base * rng.uniform(0.3, 1.6)), dec) for _ in cats]
        series.append([nm, vals])
    unit = rng.choice(UNITS)
    title = rng.choice(["", f"{key}별 {names[0]} 현황{(' ' + unit) if unit else ''}", f"{names[0]} 추이", f"{key}별 비교"])
    return {"cats": cats, "series": series, "title": title, "corner": key}


def pie_spec(rng: random.Random) -> dict:
    """원그래프용 합성 표: 계열 하나, 범주 3~8개. 절반은 합이 100 인 비중(%)."""
    key = rng.choice(list(VOCAB))
    voc = VOCAB[key]
    n = rng.randint(3, min(len(voc), 8))
    start = rng.randint(0, len(voc) - n) if key in ("연도", "월", "분기", "연령대") else None
    cats = voc[start:start + n] if start is not None else rng.sample(voc, n)
    name = rng.choice(SERIES_VOCAB)
    if rng.random() < 0.5:
        w = [rng.uniform(0.05, 1.0) for _ in cats]
        vals = [round(x / sum(w) * 100, 1) for x in w]
        vals[-1] = round(100 - sum(vals[:-1]), 1)
        if vals[-1] <= 0:
            vals = [round(100 / n, 1)] * (n - 1) + [round(100 - round(100 / n, 1) * (n - 1), 1)]
        title = rng.choice(["", f"{key}별 {name} 비중(%)", f"{name} 구성비", f"{key}별 구성(%)"])
    else:
        mag = 10 ** rng.randint(1, 5)
        dec = rng.choice([0, 0, 1]) if mag < 1000 else 0
        vals = [round(max(0.1, mag * rng.uniform(0.1, 1.0)), dec) for _ in cats]
        unit = rng.choice(UNITS)
        title = rng.choice(["", f"{key}별 {name}{(' ' + unit) if unit else ''}", f"{name} 현황"])
    return {"cats": cats, "series": [[name, vals]], "title": title, "corner": key}


KINDS = ("pie", "group", "line", "stack")
MULTI = ("group", "stack")


def fits(d: dict, kind: str) -> dict | None:
    """실제 표 데이터(same_scale 뒤)를 이 종류로 그릴 수 있게 고른다. 안 되면 None."""
    pos = all(v > 0 for s in d["series"] for v in s[1])
    if kind == "pie":
        if not (d["series"] and len(d["cats"]) <= 8 and all(v > 0 for v in d["series"][0][1])):
            return None
        return {**d, "series": d["series"][:1]}
    if kind in MULTI and len(d["series"]) < 2:
        return None
    if kind == "stack" and not pos:
        return None
    return dict(d)


def real_pool(ds: Path, split: str) -> list[dict]:
    """그 분할의 실제 데이터 표에서 차트로 그릴 수 있는 것(평가 분할은 쓰지 않는다)."""
    if split == "test":
        raise ValueError("평가 분할 표는 학습 차트에 쓰지 않는다")
    pool = []
    for line in open(ds / f"{split}.jsonl"):
        r = json.loads(line)
        for e in (x for x in r["elements"] if x["type"] == "table" and not x.get("layout")):
            d = chart_data(e)
            d = same_scale(d, 4) if d else None
            if d:
                pool.append({**d, "doc": r["doc"]})
    return pool


def kind_spec(kind: str, rng: random.Random, pool: list[dict], real_frac: float, split: str) -> tuple[dict, str]:
    """이 종류로 그릴 표: real_frac 몫은 실제 표(학습 분할이면 값 흔들기), 나머지는 합성. (spec, doc) 를 돌려준다."""
    if pool and rng.random() < real_frac:
        for _ in range(50):
            d = pool[rng.randrange(len(pool))]
            f = fits(d, kind)
            if f:
                spec = jitter(f, rng) if split == "train" else f
                spec["title"] = rng.choice(["", d["corner"] if d["corner"] != "구분" else "", f"{d['series'][0][0]} 현황"])
                return spec, d["doc"]
    if kind == "pie":
        return pie_spec(rng), "synth"
    return synth_spec(rng, k=rng.choice([2, 3, 3, 4]) if kind in MULTI else None), "synth"


def kind_set(out: Path, kinds: list[str] | str, n_train: int, n_val: int, ds: Path | None = None, tag: str = "",
             real_frac: float = 0.0, no_labels_frac: float | None = None) -> dict:
    """정한 종류만 더 만든다(종류를 돌아가며). 학습·검증 파일만, 평가 세트는 건드리지 않는다.
    한 종류·tag 없음·real_frac 0·no_labels_frac None 이면 예전 원그래프 세트(D-024)와 같은 차트가 나온다."""
    kinds = [kinds] if isinstance(kinds, str) else list(kinds)
    bad = [k for k in kinds if k not in KINDS]
    if bad or not kinds:
        raise SystemExit(f"--kind 는 {','.join(KINDS)} 중에서 고른다: {bad}")
    legacy = kinds == ["pie"] and not tag and not real_frac and no_labels_frac is None
    (out / "img").mkdir(parents=True, exist_ok=True)
    stats = {}
    for split, n in (("train", n_train), ("val", n_val)):
        pool = real_pool(ds, split) if ds and real_frac > 0 else []
        rows = []
        for i in range(n):
            kind = kinds[i % len(kinds)]
            cid = f"{tag}{kind}_{split}_{i:05d}"
            rng = random.Random(int(hashlib.sha1(cid.encode()).hexdigest(), 16))
            if legacy:
                spec, doc = pie_spec(rng), cid
            else:
                spec, doc = kind_spec(kind, rng, pool, real_frac, split)
            lab = None if no_labels_frac is None else rng.random() >= no_labels_frac
            spec = plain_glyphs(spec)
            img = out / "img" / f"{cid}.png"
            drawn = render(spec, img, rng, force=kind, labels_force=lab)
            if drawn["kind"] != kind:
                img.unlink(missing_ok=True)
                continue
            el = {"type": "chart", "kind": kind, "labels": drawn["labels"], "title": spec["title"],
                  "corner": spec["corner"], "cats": spec["cats"], "series": drawn["series"]}
            rows.append({"id": cid, "doc": doc, "page": 1, "split": split, "image": f"img/{cid}.png", "image_area": 1.0,
                         "target_md": target(spec["title"], spec["corner"], spec["cats"], drawn["series"], drawn["dec"]),
                         "elements": [el]})
        with open(out / f"{split}.jsonl", "w") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        stats[split] = {"charts": len(rows), "labels": sum(r["elements"][0]["labels"] for r in rows),
                        "real": 0 if legacy else sum(r["doc"] != "synth" for r in rows),
                        "kinds": {k: sum(r["elements"][0]["kind"] == k for r in rows) for k in kinds}}
    (out / "stats.json").write_text(json.dumps(stats, ensure_ascii=False, indent=1))
    print(json.dumps(stats, ensure_ascii=False))
    return stats


def jitter(spec: dict, rng: random.Random) -> dict:
    """실제 표 값을 흔든 학습용 변형(같은 자릿수 유지)."""
    dec = decimals([v for s in spec["series"] for v in s[1]])
    series = [[n, [round(v * rng.uniform(0.6, 1.4), dec) for v in vals]] for n, vals in spec["series"]]
    return {**spec, "series": series}


# ---------------- 만들기 ----------------
def plain_glyphs(spec: dict) -> dict:
    """몇몇 한글 글꼴에 없는 전각 물결(～)은 차트에서 빈 네모로 그려져 정답과 어긋나므로 반각(~)으로 바꾼다."""
    fix = lambda t: t.replace("\uff5e", "~") if isinstance(t, str) else t
    spec = dict(spec)
    spec["cats"] = [fix(c) for c in spec["cats"]]
    spec["series"] = [(fix(n), v) for n, v in spec["series"]]
    for k in ("title", "corner"):
        if k in spec:
            spec[k] = fix(spec[k])
    return spec


def eval_set(ds: Path, out: Path, name: str, per_table: int, n_synth: int) -> None:
    """평가 분할의 실제 표로 양식을 바꿔 가며 per_table 장씩 + 학습과 겹치지 않는 씨앗의 합성 차트 n_synth 장."""
    (out / "img").mkdir(parents=True, exist_ok=True)
    jobs = []
    for line in open(ds / "test.jsonl"):
        r = json.loads(line)
        for ti, e in enumerate(x for x in r["elements"] if x["type"] == "table" and not x.get("layout")):
            d = chart_data(e)
            d = same_scale(d, 4) if d else None
            if d:
                jobs += [(f"{name}_{r['id']}_t{ti}_c{k}", r["doc"], d) for k in range(per_table)]
    jobs += [(f"{name}_synth_{i:05d}", "synth_eval", None) for i in range(n_synth)]
    gt = []
    for cid, doc, d in jobs:
        rng = random.Random(int(hashlib.sha1(cid.encode()).hexdigest(), 16))
        spec = synth_spec(rng) if d is None else dict(d)
        if d is not None:
            spec["title"] = rng.choice(["", d["corner"] if d["corner"] != "구분" else "", f"{d['series'][0][0]} 현황"])
        spec = plain_glyphs(spec)
        img = out / "img" / f"{cid}.png"
        drawn = render(spec, img, rng)
        el = {"type": "chart", "kind": drawn["kind"], "labels": drawn["labels"], "title": spec["title"],
              "corner": spec["corner"], "cats": spec["cats"], "series": drawn["series"]}
        gt.append({"id": cid, "doc": doc, "page": 1, "image": str(img.resolve()), "image_area": 1.0, "kind": "chart",
                   "elements": [el]})
    Path("data/bench").mkdir(parents=True, exist_ok=True)
    json.dump(gt, open(f"data/bench/gt_{name}.json", "w"), ensure_ascii=False, indent=1)
    kinds = {k: sum(g["elements"][0]["kind"] == k for g in gt) for k in ("bar", "barh", "group", "stack", "line", "pie")}
    print(f"{name}: {len(gt)} charts ({len(jobs) - n_synth} from real test tables, {n_synth} synthetic), kinds {kinds}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ds", default="data/ds")
    ap.add_argument("--out", default="data/charts")
    ap.add_argument("--synth", type=int, default=1200, help="학습용 합성 차트 수")
    ap.add_argument("--per-table", type=int, default=3, help="실제 표 하나당 그릴 차트 수(학습은 값 흔들기 포함)")
    ap.add_argument("--eval-name", default="", help="평가 세트만 따로 만든다(학습·검증 파일은 건드리지 않음): gt_<이름>.json")
    ap.add_argument("--eval-synth", type=int, default=0, help="--eval-name 일 때 더할 합성 차트 수(학습과 다른 씨앗)")
    ap.add_argument("--kind", default="", help="이 종류만 더 만든다(쉼표로 여러 개, 돌아가며): pie,group,line,stack. "
                    "학습 --synth 장, 검증 --val-synth 장")
    ap.add_argument("--val-synth", type=int, default=20, help="--kind 일 때 검증 차트 수")
    ap.add_argument("--tag", default="", help="--kind 일 때 차트 id 앞에 붙일 글자(예전 세트와 다른 씨앗)")
    ap.add_argument("--real-frac", type=float, default=0.0, help="--kind 일 때 실제 표(--ds 의 같은 분할)로 그릴 몫")
    ap.add_argument("--no-labels-frac", type=float, default=None, help="--kind 일 때 값 표시 없이 그릴 몫(없으면 무작위)")
    a = ap.parse_args()
    if a.kind:
        return kind_set(Path(a.out), a.kind.split(","), a.synth, a.val_synth, ds=Path(a.ds), tag=a.tag,
                        real_frac=a.real_frac, no_labels_frac=a.no_labels_frac) and None
    if a.eval_name:
        return eval_set(Path(a.ds), Path(a.out), a.eval_name, a.per_table, a.eval_synth)
    ds, out = Path(a.ds), Path(a.out)
    (out / "img").mkdir(parents=True, exist_ok=True)
    stats = {}
    for split in ("train", "val", "test"):
        rows = []
        jobs = []
        for line in open(ds / f"{split}.jsonl"):
            r = json.loads(line)
            for ti, e in enumerate(x for x in r["elements"] if x["type"] == "table" and not x.get("layout")):
                d = chart_data(e)
                d = same_scale(d, 4) if d else None
                if d:
                    for k in range(a.per_table):
                        jobs.append((f"{r['id']}_t{ti}_c{k}", r["doc"], d, k))
        if split == "train":
            jobs += [(f"synth_{i:05d}", "synth", None, 0) for i in range(a.synth)]
        for cid, doc, d, k in jobs:
            rng = random.Random(int(hashlib.sha1(cid.encode()).hexdigest(), 16))
            if d is None:
                spec = synth_spec(rng)
            else:
                spec = jitter(d, rng) if split == "train" and k > 0 else dict(d)
                spec["title"] = rng.choice(["", d["corner"] if d["corner"] != "구분" else "", f"{d['series'][0][0]} 현황"])
            spec = plain_glyphs(spec)
            img = out / "img" / f"{cid}.png"
            drawn = render(spec, img, rng)
            ser = drawn["series"]
            el = {"type": "chart", "kind": drawn["kind"], "labels": drawn["labels"], "title": spec["title"],
                  "corner": spec["corner"], "cats": spec["cats"], "series": ser}
            rows.append({"id": cid, "doc": doc, "page": 1, "split": split, "image": f"img/{cid}.png", "image_area": 1.0,
                         "target_md": target(spec["title"], spec["corner"], spec["cats"], ser, drawn["dec"]),
                         "elements": [el]})
        with open(out / f"{split}.jsonl", "w") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        stats[split] = {"charts": len(rows), "real_tables": len({j[0].rsplit('_c', 1)[0] for j in jobs if j[2]}),
                        "kinds": {k: sum(r["elements"][0]["kind"] == k for r in rows) for k in
                                  ("bar", "barh", "group", "stack", "line", "pie")}}
        if split == "test":
            gt = [{"id": r["id"], "doc": r["doc"], "page": 1, "image": str((out / r["image"]).resolve()),
                   "image_area": 1.0, "kind": "chart", "elements": r["elements"]} for r in rows]
            Path("data/bench").mkdir(parents=True, exist_ok=True)
            json.dump(gt, open("data/bench/gt_chart.json", "w"), ensure_ascii=False, indent=1)
    (out / "stats.json").write_text(json.dumps(stats, ensure_ascii=False, indent=1))
    print(json.dumps(stats, ensure_ascii=False))


if __name__ == "__main__":
    main()
