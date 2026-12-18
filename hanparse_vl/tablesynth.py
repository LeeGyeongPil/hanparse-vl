"""여러 줄 머리·병합 칸·넓은 통계표 모양의 합성 표 쪽을 만든다 (D-024).

  uv run python -m hanparse_vl.tablesynth [--out data/tsyn] [--train 1000] [--val 40]
  uv run python -m hanparse_vl.tablesynth --long [--out data/tlong] [--train 800] [--val 40]

- 공개 벤치마크에서 가장 약한 곳이 여러 줄 머리가 있는 넓은 통계표였다(E-013 통계청 넓은 표 0.54).
  보도자료 학습 표는 대부분 작고 머리가 한 줄이라, 구조를 무작위로 만든 표를 쪽 이미지로 그려 보탠다.
- 구조: 열 머리 1~3단(연도·성별·지표 × 세부 지표, colspan), 왼쪽 머리 1~2열(대분류 rowspan + 소분류, 또는
  들여쓴 소분류), 합계 행, 영문 병기 머리(<br>). 값은 천 단위 쉼표 정수·소수·증감률(− 또는 △)·빈 값(-).
- 보이는 테두리 원칙(D-018): 병합 칸의 경계는 반드시 선으로 보이게 그린다. 머리 구역은 항상 격자,
  본문은 양식에 따라 세로선·가로선을 빼되, 대분류 rowspan 이 있으면 묶음 경계 가로선은 꼭 긋는다.
  세로선을 어디에도 긋지 않은 열 경계는 여백으로 나뉜 칸으로 본다(정답에서도 칸이 나뉜다).
- 정답: 제목·단위 줄·표(HTML, 머리 행은 <th>, 행마다 줄바꿈)·주·자료 줄을 읽는 순서대로. 지시문 v4 와 같은 형식.
- 쪽: 보도자료 렌더와 같은 1190×1682(넓으면 가로 1682×1190). 쪽 id 해시 시드라 다시 만들어도 같다.
- 긴 표 모드(--long, D-026): 넓은 통계표는 정답이 4096 토큰을 넘어 잘린다. 학습 쪽 7,286장 중 정답이 3,000자를 넘는
  것은 34장뿐이라, 본문 25~60행 × 데이터 열 8~16개의 큰 표를 따로 만든다. 구조·값·테두리 규칙은 위와 같고,
  열(왼쪽 머리 열 포함)이 11개 이상이면 가로 쪽을 먼저 쓰며 글자가 표 전체를 한 쪽에 담을 만큼 작아진다(최소 12px, 안 되면 구조를
  다시 뽑는다). 정답 길이는 3,000~5,500자만 받는다(보통 모드는 4,500자 이하). id 는 tlong_<split>_<i:05d>,
  기본 출력은 data/tlong. 켜지 않으면 보통 모드의 출력은 한 바이트도 바뀌지 않는다.
- 고르지 않은 머리(--irregular, D-040): 실제 통계표는 윗칸마다 아랫칸이 다르다(연도 열은 머리 높이 전체를 덮는 한 열이고
  끝의 '전년대비'만 증감·증감률로 나뉨, 평일·토요일·일요일 × 지표 × 연도 쌍 등). 열 머리를 나무로 만들어, 아랫칸이 없는 이름은
  남은 머리 높이 전체를 rowspan 으로 덮고 아랫칸이 있으면 그 잎 수만큼 colspan 한다. 행 머리·값·테두리 규칙은 보통 모드와 같다.
- 그리기 배율(--scale, D-040): 쪽 크기·글자 크기·선 두께·흐림을 함께 늘린다(1.39 ≈ A4 200dpi, 공개 벤치마크 쪽과 같은 크기).
  두 옵션 모두 켜지 않으면 출력은 한 바이트도 바뀌지 않는다. --prefix 로 쪽 id 앞부분을 바꾼다(씨앗도 id 로 정해진다).
- 출력: <out>/{train,val}.jsonl(sft.py --extra 형식), <out>/img/<id>.png, <out>/stats.json
"""
from __future__ import annotations

import argparse, glob, hashlib, html, json, math, random, statistics
from pathlib import Path

from PIL import Image, ImageDraw, ImageFilter, ImageFont

# ---------------- 어휘 ----------------
ROW_TREES = {
    "지역": {
        "서울": ["종로구", "중구", "용산구", "성동구", "광진구"],
        "부산": ["중구", "서구", "동구", "영도구", "부산진구"],
        "경기": ["수원시", "성남시", "고양시", "용인시", "부천시"],
        "강원": ["춘천시", "원주시", "강릉시", "동해시"],
        "충남": ["천안시", "공주시", "보령시", "아산시"],
        "전남": ["목포시", "여수시", "순천시", "나주시"],
        "경북": ["포항시", "경주시", "김천시", "안동시"],
    },
    "산업": {
        "광업·제조업": ["식료품", "섬유제품", "화학제품", "전자부품", "자동차"],
        "건설업": ["종합건설업", "전문직별 공사업"],
        "서비스업": ["도매 및 소매업", "운수 및 창고업", "숙박 및 음식점업", "정보통신업", "금융 및 보험업"],
        "농림어업": ["농업", "임업", "어업"],
    },
    "연령": {
        "청년층": ["15~19세", "20~24세", "25~29세"],
        "중장년층": ["30~39세", "40~49세", "50~59세"],
        "고령층": ["60~64세", "65~69세", "70세 이상"],
    },
    "학교급": {
        "초등학교": ["국립", "공립", "사립"],
        "중학교": ["국립", "공립", "사립"],
        "고등학교": ["일반고", "특수목적고", "특성화고", "자율고"],
    },
    "가구": {
        "1인 가구": ["20대 이하", "30~40대", "50~60대", "70대 이상"],
        "2인 가구": ["부부", "부모와 자녀", "기타"],
        "3인 이상 가구": ["3인", "4인", "5인 이상"],
    },
}
ROW_FLAT = {
    "시도": ["서울", "부산", "대구", "인천", "광주", "대전", "울산", "세종", "경기", "강원", "충북", "충남", "전북",
           "전남", "경북", "경남", "제주"],
    "연도": [f"{y}년" for y in range(2010, 2026)],
    "월": [f"{m}월" for m in range(1, 13)],
    "분기": [f"{y}. {q}/4" for y in (2022, 2023, 2024, 2025) for q in (1, 2, 3, 4)],
    "소득분위": ["1분위", "2분위", "3분위", "4분위", "5분위"],
    "품목": ["반도체", "자동차", "석유제품", "선박", "일반기계", "철강", "디스플레이", "무선통신", "화장품", "농수산식품",
           "석유화학", "자동차부품", "컴퓨터", "섬유류", "가전"],
    "연령": ["15~19세", "20~29세", "30~39세", "40~49세", "50~59세", "60~69세", "70세 이상"],
    "기관": ["중앙부처", "광역자치단체", "기초자치단체", "공기업", "준정부기관", "기타공공기관", "지방공기업"],
}
# 긴 표 모드 전용 어휘(D-026): 시도 아래에 붙는 구·시 이름, 줄 수가 많은 평면 행 머리
SGG = ["중구", "동구", "서구", "남구", "북구", "수성구", "달서구", "신시가지", "읍·면"]
ROW_LONG_FLAT = {
    "월": [f"{y}. {m}월" for y in range(2022, 2026) for m in range(1, 13)],
    "연월": [f"{y}.{m:02d}" for y in range(2020, 2026) for m in range(1, 13)],
    "연령": [f"{a}세" for a in range(0, 100)],
}
LONG_ROWS, LONG_COLS = (25, 60), (8, 16)           # 본문 행 수·데이터 열 수 범위
MD_BOUNDS = {False: (0, 4500), True: (3000, 5500)}  # 정답 글자 수 범위(보통·긴 표)
TOTALS = ["계", "합계", "전체", "전국", "총계"]
COL_TOP = [
    ["2021", "2022", "2023", "2024"], ["2022", "2023", "2024p"], ["2023", "2024", "2025"],
    ["계", "남자", "여자"], ["전체", "도시", "농촌"],
    ["인구", "가구", "주택"], ["수출", "수입", "무역수지"], ["출생아", "사망자", "혼인"],
    ["2024. 1/4", "2/4", "3/4", "4/4"], ["상반기", "하반기"], ["전년 동월", "당월"],
]
COL_SUB = [
    ["인원", "비율"], ["금액", "구성비", "증감률"], ["남자", "여자"], ["계", "남", "여"], ["건수", "금액"],
    ["사업체수", "매출액"], ["수", "%"], ["실적", "증감"], ["예산", "집행", "집행률"], ["가구수", "가구원수"],
]
COL_LEAF3 = [["수", "%"], ["금액", "증감률"]]
ENGLISH = {"계": "Total", "합계": "Total", "전체": "Total", "남자": "Male", "여자": "Female", "인구": "Population",
           "가구": "Households", "주택": "Housing", "비율": "Ratio", "금액": "Amount", "구성비": "Share",
           "증감률": "Change", "수출": "Exports", "수입": "Imports", "출생아": "Births", "사망자": "Deaths",
           "인원": "Persons", "건수": "Cases", "구분": "Classification"}
CORNERS = ["구분", "구 분", "{k}별", "항목"]
UNITS = ["(단위: 명, %)", "(단위: 천명)", "(단위: 억원, %)", "(단위: 백만 달러, %)", "(단위: 개, 명)", "(단위: 가구, %)",
         "(단위: 건, 백만원)", "(단위: 천톤)", "단위: 명", "[단위: 개소, %]"]
TITLES = ["{k}별 {m} 현황", "{k}별 {m} 추이", "{m} 주요 지표", "{k}·{m} 구성", "<표 {n}> {k}별 {m}", "표 {n}-{n2}. {k}별 {m}",
          "{n}. {k}별 {m} 비교"]
MEASURES = ["인구", "사업체 현황", "인구 동향", "가계 소득", "수출입 실적", "예산 집행", "주택 공급", "의료 이용",
            "학생 수", "에너지 소비", "관광객 수", "범죄 발생"]
NOTES = ["주: 1) {y}년 수치는 잠정치임", "주: 증감률은 전년 대비", "주: 반올림으로 합계가 일치하지 않을 수 있음",
         "주: 1) 외국인 포함 2) 연말 기준", "※ '-'는 해당 없음", "주: 구성비는 전체 대비 비율(%)"]
SOURCES = ["자료: 통계청, 「{s}」", "자료: {s}", "출처: 각 기관 제출 자료", "자료: 관계부처 합동"]
SURVEYS = ["인구동향조사", "인구주택총조사", "가계동향조사", "전국사업체조사", "행정자료", "무역통계"]

FONT_GLOBS = ["/System/Library/Fonts/AppleSDGothicNeo.ttc", "/System/Library/Fonts/Supplemental/AppleGothic.ttf",
              "/System/Library/Fonts/Supplemental/AppleMyungjo.ttf",
              "/System/Library/AssetsV2/com_apple_MobileAsset_Font*/*/AssetData/NanumGothic.ttc",
              "/usr/share/fonts/**/Nanum*.ttf", "/usr/share/fonts/**/NotoSansCJK*.tt[cf]"]
# 나눔명조(NanumMyeongjo.ttc)는 21px 근처에서 숫자 7 의 획이 끊겨 그려져(글꼴 안 비트맵) 뺐다.
PAGE = (1190, 1682)
SCALE = 1.0  # --scale: 쪽·글자·선을 함께 늘리는 배율(1.0 이면 예전과 같다)
_FONTS: list[str] | None = None
# 고르지 않은 머리(--irregular) 어휘
YEARS = [str(y) for y in range(2013, 2026)]
CHANGE_GROUPS = [("전년대비", ["증감", "증감률"]), ("전년 대비", ["증감", "증감률(%)"]), ("증감", ["차이", "%"]),
                 ("전년동기대비", ["증감", "증감률"])]
SPLIT_TOP = [["평일", "토요일", "일요일"], ["남자", "여자"], ["도시", "농촌"], ["상반기", "하반기"], ["수도권", "비수도권"]]
MEASURE_SUB = [["평균시간", "행위자 비율", "행위자 평균시간"], ["인원", "비율"], ["금액", "구성비"], ["건수", "증감률"],
               ["사업체수", "종사자수"]]
YEAR_PAIR = [["2019", "2024"], ["2023", "2024"], ["전년", "금년"], ["2024", "2025"]]


def usable_fonts() -> list[str]:
    """한글·숫자가 표에 쓰는 크기(13~26px)에서 실제로 찍히는 글꼴 파일. 빈 비트맵 글꼴(D-022)은 뺀다."""
    global _FONTS
    if _FONTS is None:
        _FONTS = []
        for pat in FONT_GLOBS:
            for path in sorted(glob.glob(pat, recursive=True)):
                if all(_draws(path, s) for s in range(13, 27)):
                    _FONTS.append(path)
    return _FONTS


def _draws(path: str, size: int) -> bool:
    try:
        f = ImageFont.truetype(path, size)
    except OSError:
        return False
    im = Image.new("L", (size * 4, size * 2), 255)
    ImageDraw.Draw(im).text((2, 2), "가힣1,%", font=f, fill=0)
    return im.getextrema()[0] < 128


# ---------------- 구조 ----------------
def cell(r, c, text, rs=1, cs=1):
    return {"r": r, "c": c, "rs": rs, "cs": cs, "text": text}


def fmt_value(rng: random.Random, kind: str, mag: float, neg: str) -> str:
    if rng.random() < 0.04:
        return rng.choice(["-", "-", "…", "x"])
    if kind == "count":
        return f"{int(mag * rng.uniform(0.2, 1.8)):,}"
    if kind == "ratio":
        return f"{rng.uniform(0.1, 99.9):.1f}"
    if kind == "dec2":
        return f"{rng.uniform(0.01, 9.99):.2f}"
    v = rng.uniform(-25, 25)
    s = f"{abs(v):.1f}"
    return (neg + s) if v < 0 else s


def col_tree(rng: random.Random, wide: bool) -> list[list[str]]:
    """열 머리 단들. [[윗단 이름…], [아랫단 이름…], …] — 각 단의 이름은 바로 윗단의 칸마다 반복된다."""
    levels = rng.choice([1, 2, 2, 2, 3]) if wide else rng.choice([1, 2, 2])
    top = rng.choice(COL_TOP)
    if levels == 1:
        extra = rng.sample(COL_SUB, 1)[0] if rng.random() < 0.4 else []
        return [top + [x for x in extra if x not in top]]
    sub = rng.choice([s for s in COL_SUB if not set(s) & set(top)])
    out = [top, sub]
    if levels == 3:
        out.append(rng.choice([s for s in COL_LEAF3 if not set(s) & set(sub)]))
    return out


def leaf_kind(name: str, rng: random.Random) -> str:
    if name in ("비율", "구성비", "%", "집행률"):
        return "ratio"
    if name in ("증감률", "증감"):
        return "rate"
    return rng.choice(["count", "count", "count", "dec2"]) if name not in ("인원", "건수", "가구수") else "count"


def col_tree_irregular(rng: random.Random) -> list[tuple]:
    """고르지 않은 열 머리 나무: [(이름, [아랫칸…]), …]. 아랫칸이 빈 목록이면 잎(남은 머리 높이 전체를 덮는 한 열)."""
    kind = rng.choice(["years", "years", "groups", "split"])
    if kind == "years":                          # 연도 잎 + 몇몇 연도에 구성비 + 끝의 증감 묶음
        n = rng.randint(3, 9)
        st = rng.randint(0, len(YEARS) - n)
        share = rng.random() < 0.35
        nodes = []
        for i, y in enumerate(YEARS[st:st + n]):
            if share and i in (0, n - 1):
                nodes.append((y, [("값", []), ("구성비", [])]) if rng.random() < 0.5 else (y, [("", []), ("구성비", [])]))
            else:
                nodes.append((y, []))
        if rng.random() < 0.8:
            g, kids = rng.choice(CHANGE_GROUPS)
            nodes.append((g, [(k, []) for k in kids]))
        return [(nm if nm else "", ch) for nm, ch in nodes]
    if kind == "groups":                         # 윗칸마다 아랫칸이 있거나 없거나
        top = rng.choice(COL_TOP)
        out = []
        for t in top:
            if rng.random() < 0.55:
                sub = rng.choice([s for s in COL_SUB if not set(s) & set(top)])
                out.append((t, [(s, []) for s in sub]))
            else:
                out.append((t, []))
        if all(not k for _, k in out):
            out[-1] = (out[-1][0], [(s, []) for s in rng.choice(COL_SUB) if s not in top])
        return out
    tops = rng.choice(SPLIT_TOP)                 # 나눔 × 지표(일부는 연도 쌍으로 다시 나뉨)
    subs, pair = rng.choice(MEASURE_SUB), rng.choice(YEAR_PAIR)
    deep = [rng.random() < 0.6 for _ in subs]
    if not any(deep):
        deep[0] = True
    inner = [(m, [(y, []) for y in pair] if d else []) for m, d in zip(subs, deep)]
    return [(t, inner) for t in tops]


def _depth(nodes: list[tuple]) -> int:
    return 1 + max((_depth(k) for _, k in nodes if k), default=0)


def _leaves(nodes: list[tuple]) -> list[str]:
    return [x for nm, k in nodes for x in (_leaves(k) if k else [nm])]


def _leaf_paths(nodes: list[tuple], pre: tuple = ()) -> list[tuple]:
    return [p for nm, k in nodes for p in (_leaf_paths(k, pre + (nm,)) if k else [pre + (nm,)])]


def _path_kind(path: tuple, rng: random.Random) -> str:
    """잎 값의 종류: 연도·쌍 이름이 아닌 가장 아래 이름(지표)으로 정한다(예: 증감률 > 2019 → 증감률)."""
    names = [x for x in path if x and x not in YEARS and x not in {y for p in YEAR_PAIR for y in p} and x != "값"]
    if not names:
        return rng.choice(["count", "count", "dec2"])
    nm = names[-1]
    if "비율" in nm or "%" == nm or "구성비" in nm:
        return "ratio"
    if "증감" in nm or "차이" == nm:
        return "rate"
    return leaf_kind(nm, rng)


def _tree_cells(nodes: list[tuple], depth: int, c0: int, n_head: int, lab) -> list[dict]:
    out, c = [], c0
    for nm, kids in nodes:
        if kids:
            w = len(_leaves(kids))
            out.append(cell(depth, c, lab(nm), 1, w))
            out += _tree_cells(kids, depth + 1, c, n_head, lab)
            c += w
        else:
            out.append(cell(depth, c, lab(nm), n_head - depth, 1))
            c += 1
    return out


def _make_table_irregular(rng: random.Random, wide: bool) -> dict:
    """make_table 과 같은 모양의 결과를 고르지 않은 열 머리로 만든다(행 머리·값은 보통 모드와 같은 규칙)."""
    for _ in range(30):
        tree = col_tree_irregular(rng)
        if 3 <= len(_leaves(tree)) <= (16 if wide else 10):
            break
    english = rng.random() < 0.15
    two_level = rng.random() < 0.55
    if two_level:
        key = rng.choice(list(ROW_TREES))
        tree_r = ROW_TREES[key]
        groups = rng.sample(list(tree_r), rng.randint(2, min(4, len(tree_r))))
        rows = [(g, [c for c in tree_r[g][:rng.randint(2, len(tree_r[g]))]]) for g in groups]
        layout = rng.choice(["span", "span", "indent"])
    else:
        key = rng.choice(list(ROW_FLAT))
        voc = ROW_FLAT[key]
        n = rng.randint(4, min(len(voc), 16 if wide else 12))
        st = rng.randint(0, len(voc) - n)
        rows = [(x, []) for x in (voc[st:st + n] if key in ("연도", "월", "분기", "연령", "소득분위") else rng.sample(voc, n))]
        layout = "flat"
    total = rng.random() < 0.6
    n_stub = 2 if layout == "span" else 1
    n_head = _depth(tree)
    leaves = _leaves(tree)
    cols = n_stub + len(leaves)
    lab = lambda t: f"{t}<br>{ENGLISH[t]}" if english and t in ENGLISH else t
    corner = rng.choice(CORNERS).format(k=key)
    cells = [cell(0, 0, lab(corner), n_head, n_stub)] + _tree_cells(tree, 0, n_stub, n_head, lab)
    kinds = [_path_kind(p, rng) for p in _leaf_paths(tree)]
    mag = 10 ** rng.randint(2, 6)
    neg = rng.choice(["-", "-", "△", "▽"])
    r, grp, indent = n_head, [], set()

    def value_row(r):
        return [cell(r, n_stub + j, fmt_value(rng, k, mag, neg)) for j, k in enumerate(kinds)]

    if total:
        cells.append(cell(r, 0, rng.choice(TOTALS), 1, n_stub)); cells += value_row(r); r += 1
    for g, kids in rows:
        if layout == "span":
            cells.append(cell(r, 0, g, len(kids), 1))
            grp.append((r, r + len(kids)))
            for kid in kids:
                cells.append(cell(r, 1, kid)); cells += value_row(r); r += 1
        else:
            start = r
            cells.append(cell(r, 0, g)); cells += value_row(r); r += 1
            for kid in kids:
                cells.append(cell(r, 0, kid)); indent.add(r); cells += value_row(r); r += 1
            if kids:
                grp.append((start, r))
    return {"cells": cells, "rows": r, "cols": cols, "n_head": n_head, "n_stub": n_stub, "groups": grp,
            "indent": indent, "key": key, "english": english}


def make_table(rng: random.Random, wide: bool, long: bool = False, irregular: bool = False) -> dict:
    """무작위 표 구조와 값. 돌려주는 것: cells(격자 칸), n_head(머리 행 수), n_stub(왼쪽 머리 열 수), rows, cols,
    groups(대분류 묶음의 [시작 행, 끝 행) — 경계 가로선용), indent(들여쓸 행), english(영문 병기 여부)."""
    if irregular:
        return _make_table_irregular(rng, wide)
    levels = col_tree(rng, wide)
    n_leaf = lambda lv: math.prod(len(x) for x in lv)
    if long:                                                    # 데이터 열이 8~16개가 될 때까지 다시 뽑는다
        for _ in range(60):
            if LONG_COLS[0] <= n_leaf(levels) <= LONG_COLS[1]:
                break
            levels = col_tree(rng, True)
    english = rng.random() < 0.15
    lead_total = len(levels) > 1 and rng.random() < 0.3        # 맨 앞 '계' 열(머리 전체 높이 rowspan)
    if long and n_leaf(levels) >= LONG_COLS[1]:
        lead_total = False                                     # 데이터 열 16개 상한
    # 행 머리
    two_level = rng.random() < 0.55
    if two_level:
        if long:                                               # 시도 6~13곳 × 구·시 2~5개
            key = "지역"
            rows = [(g, rng.sample(SGG, rng.randint(2, 5))) for g in rng.sample(ROW_FLAT["시도"], rng.randint(6, 13))]
        else:
            key = rng.choice(list(ROW_TREES))
            tree = ROW_TREES[key]
            groups = rng.sample(list(tree), rng.randint(2, min(4, len(tree))))
            rows = [(g, [c for c in tree[g][:rng.randint(2, len(tree[g]))]]) for g in groups]
        layout = rng.choice(["span", "span", "indent"])
    elif long:
        key = rng.choice(list(ROW_LONG_FLAT))
        voc = ROW_LONG_FLAT[key]
        n = rng.randint(LONG_ROWS[0], min(len(voc), LONG_ROWS[1]))
        st = rng.randint(0, len(voc) - n)
        rows = [(x, []) for x in voc[st:st + n]]
        layout = "flat"
    else:
        key = rng.choice(list(ROW_FLAT))
        voc = ROW_FLAT[key]
        n = rng.randint(4, min(len(voc), 16 if wide else 12))
        st = rng.randint(0, len(voc) - n)
        rows = [(x, []) for x in (voc[st:st + n] if key in ("연도", "월", "분기", "연령", "소득분위") else rng.sample(voc, n))]
        layout = "flat"
    total = rng.random() < 0.6
    n_stub = 2 if layout == "span" else 1
    n_head = len(levels)
    leaves = [[]]
    for lv in levels:
        leaves = [p + [x] for p in leaves for x in lv]
    n_val = len(leaves) + (1 if lead_total else 0)
    cols = n_stub + n_val
    cells = []
    corner = rng.choice(CORNERS).format(k=key)
    lab = lambda t: f"{t}<br>{ENGLISH[t]}" if english and t in ENGLISH else t
    cells.append(cell(0, 0, lab(corner), n_head, n_stub))
    c0 = n_stub
    if lead_total:
        cells.append(cell(0, c0, lab(rng.choice(["계", "합계", "전체"])), n_head, 1)); c0 += 1
    span = len(leaves)
    for li, lv in enumerate(levels):
        span //= len(lv)
        reps = len(leaves) // (span * len(lv))
        for k in range(reps):
            for j, name in enumerate(lv):
                cells.append(cell(li, c0 + (k * len(lv) + j) * span, lab(name), 1, span))
    kinds = ([leaf_kind("계", rng)] if lead_total else []) + [leaf_kind(p[-1], rng) for p in leaves]
    mag = 10 ** rng.randint(2, 6)
    neg = rng.choice(["-", "-", "△", "▽"])
    r = n_head
    grp, indent = [], set()

    def value_row(r):
        return [cell(r, n_stub + j, fmt_value(rng, k, mag, neg)) for j, k in enumerate(kinds)]

    if total:
        cells.append(cell(r, 0, rng.choice(TOTALS), 1, n_stub)); cells += value_row(r); r += 1
    for g, kids in rows:
        if layout == "span":
            cells.append(cell(r, 0, g, len(kids), 1))
            grp.append((r, r + len(kids)))
            for kid in kids:
                cells.append(cell(r, 1, kid)); cells += value_row(r); r += 1
        else:
            start = r
            cells.append(cell(r, 0, g)); cells += value_row(r); r += 1
            for kid in kids:
                cells.append(cell(r, 0, kid)); indent.add(r); cells += value_row(r); r += 1
            if kids:
                grp.append((start, r))
    return {"cells": cells, "rows": r, "cols": cols, "n_head": n_head, "n_stub": n_stub, "groups": grp,
            "indent": indent, "key": key, "english": english}


def table_html(t: dict) -> str:
    esc = lambda s: "<br>".join(html.escape(x) for x in s.split("<br>"))
    out = ["<table>"]
    for r in range(t["rows"]):
        tag = "th" if r < t["n_head"] else "td"
        row = sorted((c for c in t["cells"] if c["r"] == r), key=lambda c: c["c"])
        out.append("<tr>" + "".join(
            f"<{tag}" + (f' rowspan="{c["rs"]}"' if c["rs"] > 1 else "") + (f' colspan="{c["cs"]}"' if c["cs"] > 1 else "")
            + f">{esc(c['text'])}</{tag}>" for c in row) + "</tr>")
    out.append("</table>")
    return "\n".join(out)


# ---------------- 그리기 ----------------
def layout(t: dict, font: ImageFont.FreeTypeFont, pad: int) -> tuple[list[int], list[int]]:
    """열 너비·행 높이(px). 병합 칸이 넓으면 그 칸이 덮는 열·행을 고르게 늘린다."""
    lh = int(font.size * 1.35)
    W = [0] * t["cols"]
    H = [0] * t["rows"]
    tw = lambda s: max(font.getlength(x) for x in s.split("<br>"))
    for c in sorted(t["cells"], key=lambda c: (c["cs"], c["rs"])):
        ind = font.size if c["r"] in t["indent"] and c["c"] == 0 else 0
        need_w = tw(c["text"]) + 2 * pad + ind
        need_h = lh * (c["text"].count("<br>") + 1) + pad
        cs, rs = range(c["c"], c["c"] + c["cs"]), range(c["r"], c["r"] + c["rs"])
        have = sum(W[i] for i in cs)
        if have < need_w:
            for i in cs: W[i] += (need_w - have) / len(cs)
        have = sum(H[i] for i in rs)
        if have < need_h:
            for i in rs: H[i] += (need_h - have) / len(rs)
    return [int(w + 0.5) for w in W], [int(h + 0.5) for h in H]


def draw_page(t: dict, texts: dict, rng: random.Random, path: Path, long: bool = False) -> bool:
    """표 쪽을 그린다. 쪽에 들어가지 않으면 False. 긴 표 모드는 열(왼쪽 머리 열 포함)이 11개 이상이면 가로 쪽을 먼저 쓰고,
    글자를 12px 까지 줄이며 칸 안쪽 여백도 줄여 한 쪽에 담는다."""
    fonts = usable_fonts()
    fpath = rng.choice(fonts)
    size = round(rng.randint(15, 22) * SCALE)
    pg = (round(PAGE[0] * SCALE), round(PAGE[1] * SCALE))
    pages = (pg[::-1], pg) if long and t["cols"] >= 11 else (pg, pg[::-1])
    for page in pages:
        for s in range(size, round((11 if long else 12) * SCALE), -1):
            font = ImageFont.truetype(fpath, s)
            pad = max(4, s // 3) if long else max(6, s // 2)
            W, H = layout(t, font, pad)
            margin = int(page[0] * rng.uniform(0.06, 0.1))
            head_h = int(s * 1.6) * 3
            if sum(W) <= page[0] - 2 * margin and sum(H) + head_h * 2 <= page[1] - 2 * margin:
                return _render(t, texts, rng, path, page, font, fpath, pad, W, H, margin)
    return False


def _render(t, texts, rng, path, page, font, fpath, pad, W, H, margin) -> bool:
    s = font.size
    bg = rng.choice([(255, 255, 255)] * 4 + [(252, 251, 247)])
    im = Image.new("RGB", page, bg)
    d = ImageDraw.Draw(im)
    big = ImageFont.truetype(fpath, int(s * rng.uniform(1.2, 1.5)))
    ink = rng.choice([(0, 0, 0), (30, 30, 30), (20, 20, 60)])
    line = rng.choice([(0, 0, 0), (90, 90, 90), (60, 60, 60)])
    tx = margin + (page[0] - 2 * margin - sum(W)) // 2 if rng.random() < 0.6 else margin
    y = margin
    if texts["title"]:
        tw = big.getlength(texts["title"])
        x = (page[0] - tw) // 2 if rng.random() < 0.5 else tx
        d.text((x, y), texts["title"], font=big, fill=ink)
        y += int(big.size * 1.8)
    if texts["unit"]:
        d.text((tx + sum(W) - font.getlength(texts["unit"]), y), texts["unit"], font=font, fill=ink)
        y += int(s * 1.6)
    X = [tx]
    for w in W: X.append(X[-1] + w)
    Y = [y]
    for h in H: Y.append(Y[-1] + h)
    nh, ns = t["n_head"], t["n_stub"]
    head_fill = rng.choice([None, (235, 235, 235), (226, 236, 246), (240, 240, 228)])
    style = rng.choice(["grid", "grid", "stat", "stat_open"])
    body_v = style == "grid" or rng.random() < 0.5            # 본문 세로선
    every_row = style == "grid" or (style == "stat" and rng.random() < 0.5)
    thin, thick = max(1, round(SCALE)), round(rng.choice([2, 3]) * SCALE)
    if head_fill:
        d.rectangle([X[0], Y[0], X[-1], Y[nh]], fill=head_fill)
    occ = {}                                                     # 격자 칸 → 덮는 병합 칸
    for c in t["cells"]:
        for r in range(c["r"], c["r"] + c["rs"]):
            for k in range(c["c"], c["c"] + c["cs"]):
                occ[(r, k)] = c
    # 가로선: 각 행 경계에서, 위아래가 같은 병합 칸이 아닌 구간만 긋는다
    bounds = {b for g in t["groups"] for b in g}
    for r in range(t["rows"] + 1):
        if r in (0, t["rows"]):
            wdt = thick if style != "grid" else rng.choice([thin, thick])
        elif r <= nh:
            wdt = thin if r < nh else (thick if style != "grid" else thin)
        elif every_row or r in bounds:
            wdt = thin
        else:
            continue
        for k in range(t["cols"]):
            if 0 < r < t["rows"] and occ.get((r - 1, k)) is occ.get((r, k)):
                continue
            d.line([(X[k], Y[r]), (X[k + 1], Y[r])], fill=line, width=wdt)
    # 세로선: 머리 구역은 항상, 본문은 양식에 따라. 바깥 세로선은 stat_open 에서 뺀다
    for k in range(t["cols"] + 1):
        if k in (0, t["cols"]) and style == "stat_open":
            continue
        for r in range(t["rows"]):
            if r >= nh and not body_v and k != ns:
                continue
            if 0 < k < t["cols"] and occ.get((r, k - 1)) is occ.get((r, k)):
                continue
            d.line([(X[k], Y[r]), (X[k], Y[r + 1])], fill=line, width=thin)
    # 글자
    num_right = rng.random() < 0.7
    stub_center = rng.random() < 0.25                         # 대분류 rowspan 칸 가운데 정렬
    for c in t["cells"]:
        x0, x1 = X[c["c"]], X[c["c"] + c["cs"]]
        y0, y1 = Y[c["r"]], Y[c["r"] + c["rs"]]
        lines = c["text"].split("<br>")
        lh = int(s * 1.35)
        ty = (y0 + y1 - lh * len(lines)) // 2 + int(s * 0.1)
        for ln in lines:
            w = font.getlength(ln)
            if c["r"] < nh:
                x = (x0 + x1 - w) / 2
            elif c["c"] < ns:
                x = (x0 + x1 - w) / 2 if stub_center and c["rs"] > 1 else x0 + pad + (s if c["r"] in t["indent"] else 0)
            else:
                x = x1 - pad - w if num_right else (x0 + x1 - w) / 2
            d.text((x, ty), ln, font=font, fill=ink)
            ty += lh
    y = Y[-1] + int(s * 0.8)
    for note in texts["notes"]:
        d.text((tx, y), note, font=font, fill=ink)
        y += int(s * 1.5)
    if rng.random() < 0.3:
        im = im.filter(ImageFilter.GaussianBlur(rng.uniform(0.3, 0.7) * SCALE))
    im.save(path)
    return True


# ---------------- 쪽 ----------------
def make_page(pid: str, img_dir: Path, rng: random.Random, long: bool = False, irregular: bool = False) -> dict | None:
    for _ in range(60 if long else 6):
        wide = True if long else rng.random() < 0.6
        t = make_table(rng, wide, long, irregular)
        if sum(1 for c in t["cells"] if c["r"] >= t["n_head"]) > (1000 if long else 260):
            continue
        if long and not (LONG_ROWS[0] <= t["rows"] - t["n_head"] <= LONG_ROWS[1]
                         and LONG_COLS[0] <= t["cols"] - t["n_stub"] <= LONG_COLS[1]):
            continue
        m = rng.choice(MEASURES)
        title = rng.choice(TITLES).format(k=t["key"], m=m, n=rng.randint(1, 12), n2=rng.randint(1, 9)) \
            if rng.random() < 0.85 else ""
        unit = rng.choice(UNITS) if rng.random() < 0.75 else ""
        notes = []
        if rng.random() < 0.5:
            notes.append(rng.choice(NOTES).format(y=rng.choice([2024, 2025])))
        if rng.random() < 0.6:
            notes.append(rng.choice(SOURCES).format(s=rng.choice(SURVEYS)))
        texts = {"title": title, "unit": unit, "notes": notes}
        md = "\n\n".join([x for x in (title, unit) if x] + [table_html(t)] + notes)
        lo, hi = MD_BOUNDS[long]
        if not lo <= len(md) <= hi:
            continue
        img = img_dir / f"{pid}.png"
        if draw_page(t, texts, rng, img, long):
            el = {"type": "table", "rows": t["rows"], "cols": t["cols"], "layout": False,
                  "cells": [{**c, "text": c["text"].replace("<br>", "")} for c in t["cells"]]}
            return {"id": pid, "doc": pid, "page": 1, "image": f"img/{pid}.png", "image_area": 0.0, "target_md": md,
                    "elements": [el], "meta": {"n_head": t["n_head"], "n_stub": t["n_stub"], "cols": t["cols"],
                                               "rows": t["rows"], "english": t["english"]}}
    return None


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=None, help="기본 data/tsyn (--long 이면 data/tlong)")
    ap.add_argument("--long", action="store_true", help="긴 표 모드: 본문 25~60행 × 데이터 열 8~16개, 정답 3,000~5,500자")
    ap.add_argument("--irregular", action="store_true", help="고르지 않은 열 머리(D-040)")
    ap.add_argument("--scale", type=float, default=1.0, help="쪽·글자·선 배율(1.39 ≈ A4 200dpi)")
    ap.add_argument("--prefix", default=None, help="쪽 id 앞부분(기본 tsyn 또는 tlong)")
    ap.add_argument("--train", type=int, default=1000)
    ap.add_argument("--val", type=int, default=40)
    a = ap.parse_args()
    global SCALE
    SCALE = a.scale
    out = Path(a.out or ("data/tlong" if a.long else "data/tsyn"))
    (out / "img").mkdir(parents=True, exist_ok=True)
    if not usable_fonts():
        raise SystemExit("한글 글꼴을 찾지 못했다(FONT_GLOBS)")
    stats = {"fonts": [Path(f).name for f in usable_fonts()]}
    for split, n in (("train", a.train), ("val", a.val)):
        rows = []
        for i in range(n):
            pid = f"{a.prefix or ('tlong' if a.long else 'tsyn')}_{split}_{i:05d}"
            rng = random.Random(int(hashlib.sha1(pid.encode()).hexdigest(), 16))
            r = make_page(pid, out / "img", rng, a.long, a.irregular)
            if r:
                rows.append({**r, "split": split})
        with open(out / f"{split}.jsonl", "w") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        m = [r["meta"] for r in rows]
        stats[split] = {"pages": len(rows), "head_rows": {k: sum(x["n_head"] == k for x in m) for k in (1, 2, 3)},
                        "stub2": sum(x["n_stub"] == 2 for x in m), "cols_ge10": sum(x["cols"] >= 10 for x in m),
                        "english": sum(x["english"] for x in m),
                        "target_chars_mean": round(sum(len(r["target_md"]) for r in rows) / max(1, len(rows)))}
        if a.long and rows:
            n_chars = [len(r["target_md"]) for r in rows]
            body = lambda x: x["rows"] - x["n_head"]
            stats[split].update({
                "target_chars_min": min(n_chars), "target_chars_median": round(statistics.median(n_chars)),
                "target_chars_max": max(n_chars), "cols_ge11": sum(x["cols"] >= 11 for x in m),
                "rows_ge40": sum(body(x) >= 40 for x in m),
                "cols_ge11_rows_ge40": sum(x["cols"] >= 11 and body(x) >= 40 for x in m)})
    (out / "stats.json").write_text(json.dumps(stats, ensure_ascii=False, indent=1))
    print(json.dumps(stats, ensure_ascii=False))


if __name__ == "__main__":
    main()
