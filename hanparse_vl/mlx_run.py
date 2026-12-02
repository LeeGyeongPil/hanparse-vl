"""MLX 로 (LoRA 어댑터를 붙인) 모델을 평가 쪽마다 실행해 bench score 가 읽는 예측 파일을 만든다 (D-008).

  uv run --extra mlx python -m hanparse_vl.mlx_run --model <MLX 모델 경로> [--adapter <어댑터 폴더>] --tag <이름>
  uv run python -m hanparse_vl.bench score --model mlx --tag <이름> [--set dev]

- 정답 목록은 bench build-gt 가 만든 평가 세트(--set test → gt.json, dev → gt_dev.json), 지시문은 --prompt 판(bench.PROMPTS, 학습 때와 같은 판을 쓴다).
- 탐욕 디코딩(temperature 0), 최대 4096 토큰. 이미 만든 쪽은 건너뛴다(이어하기).
- 끝에서 같은 줄 묶음이 4번 넘게 되풀이되면(loop.tail_loop) 생성을 멈추고 되풀이를 한 번만 남긴다(--no-loop-stop 으로 끔).
"""
from __future__ import annotations

import argparse, json, time
from pathlib import Path

from .bench import PROMPT_DEFAULT, PROMPTS, gt_file, pred_dir
from .loop import deloop, tail_loop


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--adapter")
    ap.add_argument("--tag", required=True)
    ap.add_argument("--set", default="test", help="평가 세트: test 또는 dev")
    ap.add_argument("--max-tokens", type=int, default=4096)
    ap.add_argument("--limit", type=int, default=0, help="앞에서부터 이 쪽 수만(0 = 전부)")
    ap.add_argument("--prompt", default=PROMPT_DEFAULT, choices=sorted(PROMPTS), help="지시문 판(학습 때와 같은 판)")
    ap.add_argument("--no-loop-stop", action="store_true", help="되풀이 감지로 멈추지 않는다(예전 동작)")
    ap.add_argument("--prefill-step", type=int, default=0,
                    help="입력(쪽 이미지+지시문)을 이 토큰 수씩 나눠 처리(0 = 라이브러리 기본). 메모리가 빠듯할 때 GPU 시간 초과를 피한다")
    a = ap.parse_args()

    from mlx_vlm import load, stream_generate
    from mlx_vlm.prompt_utils import apply_chat_template

    model, processor = load(a.model, adapter_path=a.adapter)
    gt = json.load(open(gt_file(a.set)))
    out = pred_dir("mlx", a.tag); out.mkdir(parents=True, exist_ok=True)
    prompt = apply_chat_template(processor, model.config, PROMPTS[a.prompt], num_images=1, enable_thinking=False)
    for pg in gt[: a.limit or None]:
        f = out / f"{pg['id']}.md"
        if f.exists():
            continue
        t0 = time.time()
        text, r, looped = "", None, False
        kw = {"prefill_step_size": a.prefill_step} if a.prefill_step > 0 else {}
        gen = stream_generate(model, processor, prompt, image=[pg["image"]], max_tokens=a.max_tokens, temperature=0.0,
                              **kw)
        try:
            for r in gen:
                text += r.text
                if not a.no_loop_stop and r.generation_tokens % 64 == 0 and tail_loop(text):
                    looped = True
                    break
        finally:
            gen.close()
        if looped:
            text = deloop(text)
        f.write_text(text)
        st = {"id": pg["id"], "sec": round(time.time() - t0, 1), "prompt_tokens": r.prompt_tokens,
              "generation_tokens": r.generation_tokens, "peak_gb": round(r.peak_memory, 2),
              "hit_max": r.generation_tokens >= a.max_tokens, "loop_stop": looped, "chars": len(text)}
        print(st, flush=True)
        with open(out / "_stats.jsonl", "a") as fh:
            fh.write(json.dumps(st) + "\n")


if __name__ == "__main__":
    main()
