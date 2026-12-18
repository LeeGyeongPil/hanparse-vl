"""반복 루프 감지·정리 (E-011 후속).

탐욕 디코딩은 그림 속 글자처럼 짧은 줄이 이어질 때 같은 줄 묶음을 끝없이 되풀이하는 경우가 있다(최대 토큰까지 낭비).
- tail_loop(text): 글 끝에서 같은 줄 묶음(1~30 줄)이 min_repeat 번 이상 연달아 되풀이되면 (묶음 시작 위치, 주기)를 준다.
- deloop(text): 끝의 되풀이를 한 번만 남기고 지운다. 문서 안에 원래 같은 줄이 두세 번 나오는 것(min_repeat 미만)은 건드리지 않는다.
실행(mlx_run)은 스트리밍 중 이 감지가 걸리면 생성을 멈추고 deloop 한 글을 쓴다.
"""
from __future__ import annotations


def tail_loop(text: str, min_repeat: int = 4, max_period: int = 30) -> tuple[int, int] | None:
    lines = text.rstrip("\n").split("\n")
    if len(lines) > 1 and not text.endswith("\n"):
        lines = lines[:-1]  # 쓰다 만 마지막 줄은 비교에서 뺀다
    n = len(lines)
    for p in range(1, max_period + 1):
        if n < p * min_repeat:
            break
        block = lines[n - p:]
        if not any(l.strip() for l in block):
            continue
        k = 1
        while n - (k + 1) * p >= 0 and lines[n - (k + 1) * p: n - k * p] == block:
            k += 1
        if k >= min_repeat:
            return n - k * p, p
    return None


def tail_char_loop(text: str, min_repeat: int = 40, min_unit: int = 4, max_unit: int = 120,
                   min_span: int = 600) -> tuple[int, int] | None:
    """마지막 줄(쓰다 만 줄 포함) 끝에서 같은 글 조각(min_unit~max_unit 자)이 min_repeat 번 이상, min_span 자 이상
    잇달아 되풀이되면 (되풀이가 시작하는 글 위치, 조각 길이)를 준다(D-041). 줄 단위 감지(tail_loop)는 한 줄 안에서
    `<th rowspan="2"></th>` 같은 칸을 답 길이 상한까지 되풀이하는 것을 잡지 못했다(E-023 관보 표). 실제 표 한 행에
    같은 칸이 40번 넘게, 600자 넘게 이어지는 일은 없다고 본다."""
    start = text.rfind("\n") + 1
    line = text[start:]
    n = len(line)
    for u in range(min_unit, min(max_unit, n // min_repeat) + 1):
        unit = line[n - u:]
        k = 1
        while n - (k + 1) * u >= 0 and line[n - (k + 1) * u: n - k * u] == unit:
            k += 1
        if k >= min_repeat and k * u >= min_span:
            return start + n - k * u, u
    return None


def cut_char_loop(text: str, **kw) -> str:
    """줄 안 되풀이가 있으면 조각 하나만 남기고 그 뒤를 지운다."""
    hit = tail_char_loop(text, **kw)
    return text if not hit else text[: hit[0] + hit[1]]


def deloop(text: str, min_repeat: int = 4, max_period: int = 30) -> str:
    hit = tail_loop(text, min_repeat, max_period)
    if not hit:
        return text
    start, p = hit
    lines = text.rstrip("\n").split("\n")
    if len(lines) > 1 and not text.endswith("\n"):
        lines = lines[:-1]
    return "\n".join(lines[: start + p])
