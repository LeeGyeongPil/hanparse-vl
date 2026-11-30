"""mlx_vlm.train 을 그대로 부르되, 이어 학습 상태(trainer_state.safetensors)를 읽자마자 계산해 둔다.

mlx_vlm 0.8.1 의 `--resume-state` 는 옵티마이저 상태를 `mx.load` 로 읽은 뒤(지연 배열) 첫 학습 스텝의
옵티마이저 갱신 안에서야 실제로 읽는다. 그 읽기가 첫 스텝의 GPU 명령 묶음에 섞이면서 macOS 의
GPU 시간 제한(kIOGPUCommandBufferCallbackErrorTimeout)에 걸렸다(이어 학습 첫 스텝에서 6번 중 5번 재현).
읽은 직후 `mx.eval` 로 계산해 두면 같은 조건에서 정상으로 넘어간다(research/LOG.md 참고).

    python -m hanparse_vl.mlx_train <mlx_vlm.train 과 같은 인자>
"""
from __future__ import annotations

import sys

STATE_FILE = "trainer_state.safetensors"


def _eager_state_load(mx) -> None:
    orig = mx.load

    def load(path, *args, **kwargs):
        res = orig(path, *args, **kwargs)
        if str(path).endswith(STATE_FILE):
            arrays = res[0] if isinstance(res, tuple) else res
            mx.eval(list(arrays.values()) if isinstance(arrays, dict) else arrays)
        return res

    mx.load = load


def main(argv: list[str] | None = None) -> None:
    import mlx.core as mx

    _eager_state_load(mx)
    from mlx_vlm.train import main as train_main

    if argv is not None:
        sys.argv = ["mlx_vlm.train", *argv]
    train_main()


if __name__ == "__main__":
    main()
