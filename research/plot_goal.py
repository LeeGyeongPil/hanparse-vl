"""README 목표 그림: 목표 지표 9개를 실행마다 점으로, 지표마다 목표선과 함께 그린다.

  uv run --with matplotlib python research/plot_goal.py vllm__b0=원본:Base vllm__e020_s3000=E-020:E-020 \
      vllm__e021_s6000=E-021:E-021

인자는 `<pred 폴더>=<한국어 이름>:<영어 이름>`(최대 3개, 마지막이 최신 실행이라 값을 글자로 적는다).
값은 각 폴더의 채점 파일에서 읽는다: _score_<세트>.json 의 agg, KoOCR 은 _koocr_<세트>_noaihub.txt 의 종합.
docs/images/goal.{ko,en}.png 를 쓴다.
"""
from __future__ import annotations

import json, sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from plot_results import PRED, OUT, korean_font

SERIES = ["#257de0", "#f47230", "#00b894"]  # 기본 범주 색 앞 세 칸(모든 짝 색약 구분 통과)
MARKERS = ["o", "s", "D"]                     # 색만으로 구분하지 않게 모양도 다르게
TEXT, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
# (세트, 값 키, 한국어, 영어, 목표)
METRICS = [
    ("dev_mois", "text_1mCER", "dev 글자", "dev text", 0.95),
    ("dev_mois", "table_TEDS", "dev 표 TEDS", "dev table TEDS", 0.95),
    ("dev_mois", "order_tau", "dev 읽기 순서", "dev reading order", 0.95),
    ("asm", "text_1mCER", "회의록 글자", "minutes text", 0.95),
    ("asm", "order_tau", "회의록 읽기 순서", "minutes reading order", 0.95),
    ("hw2", "text_1mCER", "손글씨 글자", "handwriting text", 0.95),
    ("chart2", "chart_value_acc", "차트 수치", "chart values", 0.95),
    ("chart2", "desc_fact_acc", "차트 설명 사실", "chart description facts", 0.95),
    ("koocr_s5", "koocr_total", "공개 벤치마크 종합\n(AI Hub 출처 쪽 제외)", "KoOCR-Bench total\n(no AI Hub-sourced pages)", 0.90),
]


def value(run: Path, gset: str, key: str) -> float | None:
    if key == "koocr_total":
        f = run / f"_koocr_{gset}_noaihub.txt"
        if not f.is_file():
            return None
        lines = f.read_text().splitlines()
        for i, ln in enumerate(lines):
            if ln.startswith("engine") and i + 1 < len(lines):
                return float(lines[i + 1].split()[1])
        return None
    f = run / f"_score_{gset}.json"
    return json.load(open(f))["agg"].get(key) if f.is_file() else None


def main() -> None:
    runs = []
    for arg in sys.argv[1:]:
        d, names = arg.split("=", 1)
        ko, en = names.split(":", 1)
        runs.append(([value(PRED / d, s, k) for s, k, *_ in METRICS], ko, en))
    if not 1 <= len(runs) <= 3:
        raise SystemExit("실행은 1~3개")
    plt.rcParams.update({"font.family": korean_font(), "axes.unicode_minus": False})
    n = len(METRICS)
    for lang in ("ko", "en"):
        fig, ax = plt.subplots(figsize=(9, 5.6), dpi=150)
        ys = list(range(n))[::-1]  # 첫 지표가 위
        for y, (_, _, ko, en, goal) in zip(ys, METRICS):
            ax.plot([goal, goal], [y - 0.38, y + 0.38], color=MUTED, linewidth=1.5, zorder=1)
            ax.axhline(y, color=GRID, linewidth=0.6, zorder=0)
        offs = [0.22, 0.0, -0.22][: len(runs)] if len(runs) == 3 else [0.11, -0.11][: len(runs)] if len(runs) == 2 else [0.0]
        for k, (vals, ko, en) in enumerate(runs):
            pts = [(v, y + offs[k]) for v, y in zip(vals, ys) if v is not None]
            ax.scatter([p[0] for p in pts], [p[1] for p in pts], s=64, marker=MARKERS[k], color=SERIES[k],
                       edgecolors="#ffffff", linewidths=1.0, zorder=3, label=ko if lang == "ko" else en)
        last, name = runs[-1][0], runs[-1][1] if lang == "ko" else runs[-1][2]
        xcol = 1.035  # 최신 실행 값만 오른쪽 한 열에 글자로(대비가 낮은 색을 보완, 목표 막대와 겹치지 않게)
        ax.text(xcol, n - 0.45, name, va="center", ha="left", fontsize=8, color=MUTED)
        for v, y, m in zip(last, ys, METRICS):
            if v is not None:
                ax.text(xcol, y, f"{v:.3f}", va="center", ha="left", fontsize=8,
                        color=TEXT, fontweight="bold" if v >= m[4] else "normal", zorder=4)
        ax.set_yticks(ys)
        ax.set_yticklabels([m[2] if lang == "ko" else m[3] for m in METRICS], fontsize=9, color=TEXT)
        ax.set_xlim(0.38, 1.09)
        ax.set_ylim(-0.7, n - 0.3)
        ax.set_xticks([0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0])
        ax.tick_params(axis="x", labelsize=8, colors=MUTED, length=0)
        ax.tick_params(axis="y", length=0)
        ax.grid(axis="x", color=GRID, linewidth=0.6, zorder=0)
        for s in ("top", "right", "left"):
            ax.spines[s].set_visible(False)
        ax.spines["bottom"].set_color("#999999")
        ax.set_title("목표 지표(새 환경, 작은 세트 335쪽) — 세로 막대가 목표" if lang == "ko"
                     else "Target metrics (new setup, small sets, 335 pages) - the vertical tick is the target",
                     fontsize=11, loc="left", color=TEXT)
        ax.legend(frameon=False, fontsize=8, loc="upper left", bbox_to_anchor=(0, -0.06), ncol=len(runs))
        fig.patch.set_facecolor("#ffffff")
        fig.tight_layout()
        fig.savefig(OUT / f"goal.{lang}.png", facecolor="#ffffff")
        plt.close(fig)
        print(OUT / f"goal.{lang}.png")


if __name__ == "__main__":
    main()
