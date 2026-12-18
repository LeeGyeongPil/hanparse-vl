"""vLLM 으로 모델을 평가 쪽마다 실행해 bench score 가 읽는 예측 파일을 만든다 — mlx_run 의 NVIDIA 판 (D-036, D-037).

  python -m hanparse_vl.vllm_run --model <모델 폴더> --tag <이름> --set dev [--prompt v4] [--max-tokens 8192]
  python -m hanparse_vl.bench score --model vllm --tag <이름> --set dev
  python -m hanparse_vl.koocr score --model vllm --tag <이름> --set koocr_s5

- LoRA 어댑터는 먼저 merge_lora 로 기본 모델(bf16)에 합친 폴더를 만들어 쓴다. 8GB 에 맞게 가중치는 실행 때 FP8 로
  줄인다(--quantization fp8, bf16 그대로면 8GB 를 넘는다). 원본 기준선도 같은 경로로 잰다.
- 프롬프트는 학습(torch_train.prompt_text)과 같다: [쪽 이미지, 지시문], 생각 끔. 이미지 화소 상한도 학습과 같다(MAX_PIXELS).
- 탐욕 디코딩(temperature 0), 최대 --max-tokens 토큰. 이미 만든 쪽은 건너뛴다(이어하기). --chunk 쪽씩 묶어 돌리고 묶음마다 쓴다.
- 되풀이 멈춤: mlx_run 은 생성 중 64 토큰마다 loop.tail_loop 를 보고 걸리면 멈췄다. vLLM 은 끝까지 만든 뒤 같은 지점
  (64 토큰마다의 앞부분)을 차례로 확인해, 처음 걸린 앞부분을 deloop 해 쓴다 — 결과 글은 멈춘 것과 같다.
- --retry-loops R(> 1): 되풀이로 멈춘 쪽만 repetition_penalty R 로 한 번 더 탐욕 생성한다. 다시 만든 글이 되풀이 없이
  끝나거나 더 길면 그 글을 쓴다. _stats 의 loop_first 는 첫 생성의 되풀이, loop_stop 은 쓴 글의 되풀이, retry 는 다시 만든 글을 썼는가.
"""
from __future__ import annotations

import argparse, json, os, time
from pathlib import Path

from .bench import PROMPT_DEFAULT, PROMPTS, gt_file, pred_dir
from .loop import cut_char_loop, deloop, tail_char_loop, tail_loop
from .torch_train import MAX_PIXELS, prompt_text


def loop_cut(tok, ids: list[int], every: int = 64, in_line: bool = True) -> tuple[str, bool]:
    """64 토큰마다 앞부분을 풀어 되풀이를 보고, 처음 걸린 곳에서 멈춘 글을 준다.
    in_line 이면 줄 안 되풀이(loop.tail_char_loop, D-041)도 본다."""
    for k in range(every, len(ids) + 1, every):
        text = tok.decode(ids[:k], skip_special_tokens=True)
        if tail_loop(text):
            return deloop(text), True
        if in_line and tail_char_loop(text):
            return cut_char_loop(text), True
    return tok.decode(ids, skip_special_tokens=True), False


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--set", nargs="+", default=["dev"], help="평가 세트(bench.gt_file 이름). 여럿이면 모델을 한 번만 올려 차례로")
    ap.add_argument("--prompt", default=PROMPT_DEFAULT, choices=sorted(PROMPTS), help="지시문 판(학습 때와 같은 판)")
    ap.add_argument("--max-tokens", type=int, default=8192)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--chunk", type=int, default=16)
    ap.add_argument("--quantization", default="fp8", help="vLLM 양자화(fp8 = 실행 때 FP8, none = 그대로)")
    ap.add_argument("--max-model-len", type=int, default=10752)
    ap.add_argument("--max-num-seqs", type=int, default=4)
    ap.add_argument("--kv-gib", type=float, default=0.75, help="KV 캐시 자리(GiB). 8GB 에서는 직접 정해야 뜬다")
    ap.add_argument("--gpu-util", type=float, default=0.80)
    ap.add_argument("--max-pixels", type=int, default=MAX_PIXELS)
    ap.add_argument("--no-loop-stop", action="store_true")
    ap.add_argument("--retry-loops", type=float, default=0.0,
                    help="되풀이로 멈춘 쪽을 이 repetition_penalty 로 한 번 더 생성(0 = 안 함)")
    a = ap.parse_args()
    if a.retry_loops and (a.no_loop_stop or a.retry_loops <= 1.0):
        raise SystemExit("--retry-loops 는 1 보다 큰 값이고 되풀이 멈춤과 함께만 쓴다")

    from PIL import Image
    from vllm import LLM, SamplingParams

    out = pred_dir("vllm", a.tag); out.mkdir(parents=True, exist_ok=True)
    jobs = []
    for s in a.set:
        gt = json.load(open(gt_file(s)))[: a.limit or None]
        todo = [pg for pg in gt if not (out / f"{pg['id']}.md").exists()]
        print(f"[vllm_run] {s}: {len(gt)} pages, todo {len(todo)} -> {out}", flush=True)
        jobs.append((s, todo))
    if not any(todo for _, todo in jobs):
        return
    llm = LLM(model=a.model, quantization=None if a.quantization == "none" else a.quantization,
              max_model_len=a.max_model_len, max_num_seqs=a.max_num_seqs, enforce_eager=True,
              gpu_memory_utilization=a.gpu_util, kv_cache_memory_bytes=int(a.kv_gib * 2**30),
              max_num_batched_tokens=4096, limit_mm_per_prompt={"image": 1},
              mm_processor_kwargs={"max_pixels": a.max_pixels}, seed=0)
    proc_tok = llm.get_tokenizer()
    from transformers import AutoProcessor
    proc = AutoProcessor.from_pretrained(a.model)
    prompt = prompt_text(proc, PROMPTS[a.prompt])
    sp = SamplingParams(temperature=0.0, max_tokens=a.max_tokens, skip_special_tokens=True)
    for s, todo in jobs:
        run_set(llm, proc_tok, prompt, sp, s, todo, out, a)


def run_set(llm, proc_tok, prompt, sp, gset, todo, out, a) -> None:
    from PIL import Image
    t_set = time.time()
    # 세트가 겹치면(koocr_s5 ⊂ koocr_s20) 앞 세트에서 이미 만든 쪽은 건너뛴다
    todo = [pg for pg in todo if not (out / f"{pg['id']}.md").exists()]
    for i in range(0, len(todo), a.chunk):
        part = todo[i: i + a.chunk]
        reqs = []
        for pg in part:
            with Image.open(pg["image"]) as im:
                reqs.append({"prompt": prompt, "multi_modal_data": {"image": im.convert("RGB")}})
        t0 = time.time()
        res = llm.generate(reqs, sp, use_tqdm=False)
        sec = (time.time() - t0) / len(part)
        first = []
        for r in res:
            ids = list(r.outputs[0].token_ids)
            first.append((r.outputs[0].text, False) if a.no_loop_stop else loop_cut(proc_tok, ids))
        again = [k for k, (_, looped) in enumerate(first) if looped] if a.retry_loops else []
        second = {}
        if again:
            from vllm import SamplingParams
            sp2 = SamplingParams(temperature=0.0, max_tokens=a.max_tokens, skip_special_tokens=True,
                                 repetition_penalty=a.retry_loops)
            for k, r2 in zip(again, llm.generate([reqs[k] for k in again], sp2, use_tqdm=False)):
                ids2 = list(r2.outputs[0].token_ids)
                second[k] = (*loop_cut(proc_tok, ids2), len(ids2))
        for k, (pg, r) in enumerate(zip(part, res)):
            ids = list(r.outputs[0].token_ids)
            text, looped = first[k]
            st_retry, n_gen = False, len(ids)
            if k in second:
                t2, l2, n2 = second[k]
                if not l2 or len(t2) > len(text):
                    text, looped, st_retry, n_gen = t2, l2, True, n2
            (out / f"{pg['id']}.md").write_text(text)
            st = {"id": pg["id"], "sec": round(sec, 1), "prompt_tokens": len(r.prompt_token_ids),
                  "generation_tokens": n_gen, "hit_max": n_gen >= a.max_tokens, "loop_stop": looped,
                  "chars": len(text)}
            if a.retry_loops:
                st.update(loop_first=first[k][1], retry=st_retry)
            with open(out / "_stats.jsonl", "a") as fh:
                fh.write(json.dumps(st) + "\n")
        n_tok = sum(len(r.outputs[0].token_ids) for r in res)
        print(f"[vllm_run] {gset} {min(i + a.chunk, len(todo))}/{len(todo)} pages, {n_tok} tok in {sec * len(part):.0f}s "
              f"({n_tok / max(sec * len(part), 1e-6):.0f} tok/s)", flush=True)
    print(f"[vllm_run] {gset} done in {time.time() - t_set:.0f}s", flush=True)


if __name__ == "__main__":
    main()
