"""표·차트 설명 정답(규칙 생성)과 설명 사실 정확도 채점 (D-013, D-013a).

- 출력 구조: 데이터 표·차트 블록 바로 뒤에 `<desc>한두 문장 설명</desc>`. 전사와 분리되고 글자 채점에서 빠진다.
- 정답 설명은 표의 수치로만 만든다(사람이 지어낸 말이 없다): 가장 큰·작은 범주, 순서 있는 범주(연도·월·분기)면
  처음과 끝의 증감, 계열이 여럿이면 둘째 계열의 최댓값. 숫자로 그릴 수 없는 표(연락처·일정 등)는 설명하지 않는다.
  합계 범주(계·합계·전체 등)는 최대·최소 비교에서 뺀다.
- 사실 정확도: 모델 설명 속 숫자마다 그 쪽 표·차트의 값 또는 그 값에서 나온 값(차이·증감률·합계·행 수)과
  맞는지 본다. 범주·계열 이름 안의 숫자(2025년 등)는 숫자 주장으로 세지 않는다.
"""
from __future__ import annotations

import re

from .charts import chart_data, decimals, fmt, grid, num, same_scale

DESC = re.compile(r"<desc\b[^>]*>(.*?)(?:</desc>|\Z)", re.S | re.I)
ORDERED = re.compile(r"(\d{2,4}\s*년|\d{1,2}\s*월|[1-4]\s*분기|\d{1,2}\s*주|상반기|하반기)")
TOTAL = re.compile(r"(합계|총계|소계|총합|전체|계|합|총)")  # 합계 범주는 최대·최소 비교에서 뺀다
NUMS = re.compile(r"[-+△▲▼]?\d[\d,]*(?:\.\d+)?")


def _jong(word: str) -> bool:
    """마지막 글자에 받침이 있는가(한글이 아니면 숫자·영문 읽기 대신 '있음'으로 본다)."""
    w = word.strip()
    while True:  # 끝의 괄호 덧말 '(%)', '(천명)' 은 읽지 않는다
        w2 = re.sub(r"\s*[(\[][^()\[\]]*[)\]]$", "", w).rstrip("』」'\"’ ")
        if w2 == w or not w2:
            break
        w = w2
    if not w:
        return False
    ch = w[-1]
    if "가" <= ch <= "힣":
        return (ord(ch) - 0xAC00) % 28 != 0
    return ch in "0136781lmnLMN"  # 영·일·삼·육·칠·팔 / l·m·n 받침 소리


def josa(word: str, with_j: str, without_j: str) -> str:
    return word + (with_j if _jong(word) else without_j)


def ro(numtext: str) -> str:
    """숫자 뒤 '로/으로'. 읽었을 때 받침(ㄹ 제외)으로 끝나면 '으로'(삼·육·영, 십·백·천·만 단위)."""
    d = numtext[-1]
    if d == "0":
        return numtext + "으로"
    return numtext + ("으로" if d in "36" else "로")


def val(v: float, dec: int, unit: str) -> str:
    """값 + 단위 + '로/으로'. 단위가 있으면 단위의 받침으로 조사를 고른다."""
    t = fmt(v, dec) + unit
    if not unit:
        return ro(t)
    return t + ("으로" if _jong(unit) and not unit.endswith("%") and unit[-1] != "ㄹ" and unit not in ("일",) else "로")


def describe_data(d: dict, title: str = "") -> str:
    """차트 데이터(cats, series)로 한두 문장 설명."""
    cats, series = d["cats"], d["series"]
    units = d.get("units") or [""] * len(series)
    name, vals = series[0]
    u = units[0]
    dec = decimals([v for s in series for v in s[1]])
    idx = [i for i, c in enumerate(cats) if not TOTAL.fullmatch(c.replace(" ", ""))] or list(range(len(cats)))
    hi = max(idx, key=lambda i: vals[i])
    lo = min(idx, key=lambda i: vals[i])
    subj = title or name
    out = [f"{josa(subj, '은', '는')} {josa(cats[hi], '이', '가')} {val(vals[hi], dec, u)} 가장 크고, "
           f"{josa(cats[lo], '이', '가')} {val(vals[lo], dec, u)} 가장 작다."]
    if len(cats) >= 3 and all(ORDERED.search(c) for c in (cats[0], cats[-1])) and vals[0] != 0:
        diff = vals[-1] - vals[0]
        word = "늘었다" if diff > 0 else "줄었다"
        pct = "" if u in ("%", "%p") else f"({abs(diff) / abs(vals[0]) * 100:.1f}%)"
        out.append(f"{cats[0]} {fmt(vals[0], dec)}{u}에서 {cats[-1]} {val(vals[-1], dec, u)} "
                   f"{fmt(abs(diff), dec)}{'%p' if u == '%' else u}{pct} {word}.")
    elif len(series) > 1:
        n2, v2 = series[1]
        h2 = max(idx, key=lambda i: v2[i])
        out.append(f"{josa(n2, '은', '는')} {josa(cats[h2], '이', '가')} {val(v2[h2], dec, units[1])} 가장 크다.")
    return " ".join(out)


def describe_table(el: dict) -> str:
    """숫자로 그릴 수 있는 데이터 표만 설명한다(연락처·일정 같은 글 표는 설명 없음)."""
    d = chart_data(el)
    d = same_scale(d, 4) if d else None
    return describe_data(d) if d else ""


def facts(elements: list[dict]) -> tuple[list[float], list[str]]:
    """설명이 말할 수 있는 숫자(값과 파생값)와 이름들."""
    values, names = [], []
    for e in elements:
        if e["type"] == "chart":
            d = {"cats": e["cats"], "series": e["series"]}
            names += [e.get("title", ""), e.get("corner", "")]
        elif e["type"] == "table" and not e.get("layout"):
            g = grid(e)
            names += [c for r in g for c in r if num(c) is None]
            values += [len(g) - 1, len(g), len(g[0])]
            dd = chart_data(e)
            d = dd if dd else None
            if d is None:
                values += [v for r in g for v in (num(c) for c in r) if v is not None]
                continue
        else:
            continue
        names += d["cats"] + [s[0] for s in d["series"]]
        for _n, vals in d["series"]:
            values += vals + [sum(vals)]
            for i in range(len(vals)):
                for j in range(len(vals)):
                    if i != j:
                        values.append(abs(vals[j] - vals[i]))
                        if vals[i]:
                            values.append(round(abs(vals[j] - vals[i]) / abs(vals[i]) * 100, 1))
    return values, [n for n in names if n]


def fact_score(raw: str, elements: list[dict], strict: bool = False, read_tol: float = 0.05) -> tuple[int, int, int]:
    """(설명 수, 숫자 주장 수, 맞은 주장 수).

    값 표시가 없는 차트(labels 가 거짓)는 값을 눈금으로 어림할 수밖에 없어, 수치 채점(chart_score)이 5% 를 허용한다.
    그래서 설명의 숫자가 그런 차트의 **값 자체**와 read_tol(5%) 안이면 맞음으로 본다(D-044, 사용자 결정).
    차이·증감률·합계 같은 계산값과 값 표시가 있는 차트·표는 예전처럼 0.5% 이다. strict 이면 예전 규칙만 쓴다.
    """
    descs = DESC.findall(raw)
    values, names = facts(elements)
    read_vals = [] if strict else [abs(v) for e in elements if e["type"] == "chart" and not e.get("labels")
                                   for _n, vals in e["series"] for v in vals]
    values += [v for v in (num(n) for n in names if not re.search(r"[^\d.,\s]", n)) if v is not None]
    names = [n for n in names if re.search(r"[^\d.,\s]", n)]  # 숫자만인 이름(월 번호 등)은 지우지 않고 값으로 둔다
    claims = ok = 0
    for t in descs:
        for n in sorted(names, key=len, reverse=True):  # 이름 속 숫자는 주장이 아니다
            t = t.replace(n, " ")
        for m in NUMS.finditer(t):
            v = num(m.group(0))
            if v is None:
                continue
            claims += 1
            ok += (any(abs(abs(v) - abs(x)) <= max(0.005 * abs(x), 0.051) for x in values)
                   or any(abs(abs(v) - x) <= read_tol * x for x in read_vals))
    return len(descs), claims, ok
