"""README 결과 그림: dev 세트 채점 결과(_score_dev.json)를 모델별 막대로 그린다.

  uv run --with matplotlib python research/plot_results.py [--set=dev_vt] mlx__base4=원본:Base mlx__feas1=LoRA30:LoRA-30 ...

인자는 `<pred 폴더>=<한국어 이름>:<영어 이름>`. --set 은 채점 세트(기본 dev, _score_<세트>.json). docs/images/results.{ko,en}.png 를 쓴다.
"""
from __future__ import annotations

import json, sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

PRED = Path("data/bench/pred")
OUT = Path("docs/images")
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600"]  # 범주 색 고정 순서(파랑·주황·청록·노랑)
METRICS = [("text_1mCER", "글자 1-CER", "Text 1-CER"),
           ("text_1mCER_text_pages", "글 쪽 글자", "Text (text-only pages)"),
           ("table_TEDS", "표 TEDS", "Table TEDS"),
           ("all_text_1mCER", "그림 글자 포함 전체", "All text incl. figures")]


def korean_font() -> str:
    for name in ("Apple SD Gothic Neo", "AppleGothic", "Noto Sans CJK KR", "NanumGothic"):
        if any(f.name == name for f in font_manager.fontManager.ttflist):
            return name
    return "sans-serif"


def main() -> None:
    runs, gset = [], "dev"
    for arg in sys.argv[1:]:
        if arg.startswith("--set="):
            gset = arg.split("=", 1)[1]
            continue
        d, names = arg.split("=", 1)
        ko, en = names.split(":", 1)
        runs.append((json.load(open(PRED / d / f"_score_{gset}.json"))["agg"], ko, en))
    plt.rcParams.update({"font.family": korean_font(), "axes.unicode_minus": False})
    for lang in ("ko", "en"):
        fig, ax = plt.subplots(figsize=(9, 4.2), dpi=150)
        n, w = len(runs), 0.8 / len(runs)
        for k, (agg, ko, en) in enumerate(runs):
            xs = [i + (k - (n - 1) / 2) * w for i in range(len(METRICS))]
            ys = [agg.get(m) or 0 for m, *_ in METRICS]
            ax.bar(xs, ys, width=w - 0.03, color=SERIES[k], label=ko if lang == "ko" else en, zorder=2)
            for x, y in zip(xs, ys):
                ax.text(x, y + 0.012, f"{y:.2f}", ha="center", va="bottom", fontsize=8, color="#191919")
        ax.axhline(0.95, color="#666666", linestyle=(0, (4, 3)), linewidth=1, zorder=1)
        ax.text(len(METRICS) - 0.5, 0.955, "목표 0.95" if lang == "ko" else "target 0.95", ha="right",
                va="bottom", fontsize=8, color="#666666")
        ax.set_xticks(range(len(METRICS)))
        ax.set_xticklabels([ko if lang == "ko" else en for _, ko, en in METRICS], fontsize=9, color="#191919")
        ax.set_ylim(0, 1.05)
        ax.grid(axis="y", color="#e6e6e6", linewidth=0.6, zorder=0)
        for s in ("top", "right", "left"):
            ax.spines[s].set_visible(False)
        ax.spines["bottom"].set_color("#999999")
        ax.tick_params(axis="y", labelsize=8, colors="#666666", length=0)
        ax.set_title(("dev 60쪽 점수" if lang == "ko" else "Scores on the 60-page dev set")
                     + ("(표 정답: 보이는 테두리 기준)" if lang == "ko" and gset == "dev_vt" else
                        " (table labels follow drawn borders)" if gset == "dev_vt" else ""), fontsize=11,
                     loc="left", color="#191919")
        ax.legend(frameon=False, fontsize=8, loc="upper left", bbox_to_anchor=(0, -0.1), ncol=n)
        fig.patch.set_facecolor("#ffffff")
        fig.tight_layout()
        fig.savefig(OUT / f"results.{lang}.png", facecolor="#ffffff")
        plt.close(fig)
        print(OUT / f"results.{lang}.png")


if __name__ == "__main__":
    main()
