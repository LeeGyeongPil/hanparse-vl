"""mlx_vlm.train 을 그대로 부르되, 첫 학습 스텝이 GPU 시간 제한에 걸리지 않게 시작을 다듬는다.

macOS 는 GPU 명령 묶음 하나가 너무 오래 걸리면 `kIOGPUCommandBufferCallbackErrorTimeout` 으로 끊는다.
첫 스텝에서 이 오류가 두 번 이어졌다(research/LOG.md D-024 덧붙임, E-015):

1. 이어 학습 상태·어댑터를 `mx.load` 로 읽으면 지연 배열이라, 실제 파일 읽기가 첫 스텝의 GPU 계산에 섞인다.
   → `.safetensors` 를 읽자마자 계산해 둔다(원인을 가린 진단 때 통과한 방식).
2. mlx_vlm 0.8.1 은 첫 배치를 꺼낼 때 모든 쪽의 길이를 재려고 쪽마다 그림을 처리한다(v8 12,750줄에서 약 15분).
   그사이 메모리에 있던 모델 가중치가 압축·스왑으로 밀려날 수 있다.
   → 길이 준비 동안 MLX 가 다 쓴 버퍼를 쌓아 두는 캐시를 작게 묶어(기본 1GiB) 다른 메모리를 스왑으로 밀어내지
     않게 하고, 첫 배치가 준비된 뒤 원래 캐시 상한으로 되돌린다. 첫 스텝 전에 가중치를 작은 묶음으로
     한 번씩 읽어 다시 올린 다음 GPU 캐시를 비운다. 길이 준비·데우기에 걸린 시간과 메모리를 로그에 남긴다.
3. 메모리 고정(wired)은 기본으로 끈다. 이 맥(16GB)에서 학습의 최대 메모리는 원래 16~20GB 로 물리 메모리를
   넘고(E-011~E-014), 넘는 만큼은 페이지로 밀려나며 돌아왔다. 고정 상한 11.8GiB 를 걸면 그 여유가 없어져 첫 스텝이
   GPU 메모리 부족(kIOGPUCommandBufferCallbackErrorOutOfMemory)으로 끊겼다(E-016 첫 시도).

    python -m hanparse_vl.mlx_train <mlx_vlm.train 과 같은 인자>

`HANPARSE_WIRED=1` 이면 메모리 고정을 켠다. `HANPARSE_PREP_CACHE_GB` 로 길이 준비 동안의 캐시 상한(GiB, 0 이면
묶지 않음)을 바꾼다.
"""
from __future__ import annotations

import os
import sys
import time

WEIGHT_SUFFIX = ".safetensors"
WARM_CHUNK = 64
PREP_CACHE_GB = 1.0


def _log(msg: str) -> None:
    print(f"[hanparse] {msg}", file=sys.stderr, flush=True)


def _eager_load(mx) -> None:
    """`.safetensors` 파일(원본·어댑터·이어 학습 상태)을 읽자마자 계산해 둔다."""
    orig = mx.load

    def load(path, *args, **kwargs):
        res = orig(path, *args, **kwargs)
        if str(path).endswith(WEIGHT_SUFFIX):
            arrays = res[0] if isinstance(res, tuple) else res
            mx.eval(list(arrays.values()) if isinstance(arrays, dict) else arrays)
        return res

    mx.load = load


def _wire_memory(mx, env=os.environ) -> int | None:
    """모델 메모리를 고정해 길이 준비 동안 밀려나지 않게 한다. 고정한 바이트 수를 돌려준다."""
    if env.get("HANPARSE_WIRED", "0") != "1":
        return None
    info = getattr(mx, "device_info", None)
    setter = getattr(mx, "set_wired_limit", None)
    if info is None or setter is None:
        return None
    limit = info().get("max_recommended_working_set_size")
    if not limit:
        return None
    setter(int(limit))
    return int(limit)


def _limit_prep_cache(mx, env=os.environ) -> int | None:
    """길이 준비 동안의 MLX 버퍼 캐시 상한을 건다. 되돌릴 원래 상한을 돌려준다(걸지 않았으면 None)."""
    try:
        gb = float(env.get("HANPARSE_PREP_CACHE_GB", PREP_CACHE_GB))
    except ValueError:
        gb = PREP_CACHE_GB
    setter = getattr(mx, "set_cache_limit", None)
    if gb <= 0 or setter is None:
        return None
    return int(setter(int(gb * 2**30)))


def _mem_gb(mx) -> str:
    try:
        return (f"active {mx.get_active_memory() / 2**30:.1f} GiB, cache {mx.get_cache_memory() / 2**30:.1f} GiB, "
                f"peak {mx.get_peak_memory() / 2**30:.1f} GiB")
    except AttributeError:
        return "memory n/a"


def _leaves(tree) -> list:
    if isinstance(tree, dict):
        return [x for v in tree.values() for x in _leaves(v)]
    if isinstance(tree, (list, tuple)):
        return [x for v in tree for x in _leaves(v)]
    return [tree]


def _warm_params(mx, model, chunk: int = WARM_CHUNK) -> int:
    """가중치마다 작은 합을 계산해 메모리로 다시 올린다. 명령 묶음이 길어지지 않게 나눠 확정한다."""
    arrays = _leaves(model.parameters())
    for i in range(0, len(arrays), chunk):
        mx.eval([a.sum() for a in arrays[i : i + chunk]])
    mx.synchronize()
    mx.clear_cache()
    return len(arrays)


def _first_batch_hook(batches, on_first):
    """학습용 배치 흐름(train=True)의 첫 배치를 꺼낸 직후 on_first(걸린 초)를 부른다."""

    def wrapped(dataset, *args, **kwargs):
        it = batches(dataset, *args, **kwargs)
        if not kwargs.get("train", False):
            return it

        def gen():
            stream = iter(it)
            t = time.perf_counter()
            try:
                first = next(stream)
            except StopIteration:
                return
            on_first(time.perf_counter() - t)
            yield first
            yield from stream

        return gen()

    return wrapped


def _patch_engine(engine, mx, log=_log, restore_cache: int | None = None) -> None:
    """engine.train 을 감싸 첫 배치 준비 뒤·첫 스텝 전에 가중치를 데운다."""
    orig = engine.train

    def train(*args, **kwargs):
        model = kwargs["model"] if "model" in kwargs else args[0]
        task = kwargs["task"] if "task" in kwargs else args[5]

        def on_first(prep_s: float) -> None:
            if restore_cache is not None:
                mx.set_cache_limit(restore_cache)
            t = time.perf_counter()
            n = _warm_params(mx, model)
            log(f"first batch ready after {prep_s:.0f}s (length prep); warmed {n} arrays in "
                f"{time.perf_counter() - t:.1f}s; {_mem_gb(mx)}")

        orig_batches = task.batches
        task.batches = _first_batch_hook(orig_batches, on_first)
        try:
            return orig(*args, **kwargs)
        finally:
            task.batches = orig_batches

    engine.train = train


def main(argv: list[str] | None = None) -> None:
    import mlx.core as mx

    _eager_load(mx)
    limit = _wire_memory(mx)
    if limit:
        _log(f"wired limit {limit / 2**30:.1f} GiB")
    prev_cache = _limit_prep_cache(mx)
    if prev_cache is not None:
        _log(f"length-prep cache limit {float(os.environ.get('HANPARSE_PREP_CACHE_GB', PREP_CACHE_GB)):g} GiB "
             f"(restored to {prev_cache / 2**30:.1f} GiB at the first batch)")
    from mlx_vlm.trainer.common import engine
    from mlx_vlm.train import main as train_main

    _patch_engine(engine, mx, restore_cache=prev_cache)
    if argv is not None:
        sys.argv = ["mlx_vlm.train", *argv]
    train_main()


if __name__ == "__main__":
    main()
