"""PyTorch(QLoRA)로 쪽 읽기 LoRA 를 학습한다 — mlx_train 의 리눅스(WSL2)·NVIDIA 판 (D-036, D-037).

  python -m hanparse_vl.torch_train --model <bf16 모델 폴더> --data data/sft_v10 --output-path runs/e020 \
      --iters 3000 --learning-rate 1e-4 --warmup 50 --min-lr 1e-5 --lora-rank 16 --lora-alpha 32 \
      --max-seq-length 6400 --seed 20 --save-every 500 --steps-per-eval 250 --val-batches 20 [--resume]

- 8GB GPU 조건: 기본 모델을 4비트 NF4(이중 양자화, bf16 계산)로 올리고 언어 모델의 선형 층에만 LoRA 를 붙인다
  (주의 q/k/v/o, 선형 주의 in_proj_qkv/in_proj_z/out_proj, MLP gate/up/down — 그림 인코더·lm_head 는 그대로).
  비재진입 기울기 체크포인팅 + 입력 기울기, 손실은 liger 융합 선형 교차 엔트로피(전체 로짓을 만들지 않는다).
  prepare_model_for_kbit_training 은 쓰지 않는다(가중치를 float32 로 올려 8GB 를 넘는다).
- 한 줄 = 쪽 하나(sft 형식: messages[사용자 지시문, 모델 답], images[쪽 이미지]). 사용자 차례는 [이미지, 지시문] 순서이고
  생성 프롬프트는 생각 끔(enable_thinking=False)으로 만든다. 손실은 답과 끝 표시(<|im_end|>)에만 준다
  (mlx 의 --train-on-completions). 프롬프트와 답은 따로 토큰화해 이어 붙인다 — 실행 때 모델이 이어 쓰는 모양과 같다.
  실행(vllm_run)도 prompt_text() 로 같은 프롬프트를 만든다.
- 배치 1(쪽 1장), 기울기 누적 --grad-accum. 학습률은 0 에서 --warmup 스텝 동안 올린 뒤 cosine 으로 --min-lr 까지.
- 순서: 씨앗으로 섞은 순열을 차례로 쓴다(에폭마다 새 순열). 길이 한도(--max-seq-length)를 넘는 쪽은 자르지 않고 건너뛰어
  센다. GPU 메모리 부족이 난 쪽도 건너뛰고 센다.
- 저장: --save-every 스텝마다 <out>/step_NNNNNNN/(PEFT 어댑터)와 <out>/state.pt(옵티마이저·스케줄·난수·위치).
  --resume 이면 state.pt 와 그 스텝 어댑터에서 이어 간다(이미 쓴 쪽은 다시 보지 않는다).
  SIGTERM·SIGINT 를 받으면 그 스텝을 저장하고 끝낸다(E-018 은 밖에서 온 종료 신호로 저장 없이 끊겼다).
- 이어 학습: --init-adapter <step 폴더> 는 그 어댑터 가중치로 시작하되 옵티마이저·학습률 일정은 새로 시작한다.
  --start-pos N 은 순열의 N 번째 쪽부터 쓴다(앞 실행과 같은 씨앗이면 앞 실행이 쓴 쪽을 건너뛴다). --resume 이 먼저다.
- 기록: <out>/train_log.jsonl — 스텝마다 손실·학습률·토큰·시간·최대 메모리, --steps-per-eval 마다 검증 손실.
"""
from __future__ import annotations

import argparse, json, math, os, random, signal, time
from pathlib import Path

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

TARGETS = (r".*language_model.*\.(q_proj|k_proj|v_proj|o_proj|in_proj_qkv|in_proj_z|out_proj"
           r"|gate_proj|up_proj|down_proj)$")
IM_END = "<|im_end|>"
# 쪽 이미지 화소 상한(약 2,000 토큰). 학습 쪽(1190×1682)은 그대로이고 더 큰 사진·스캔만 줄인다. 실행도 같은 값을 쓴다
MAX_PIXELS = 2048 * 32 * 32


def prompt_text(proc, instruction: str) -> str:
    """쪽 이미지 하나 + 지시문, 생각 끔 생성 프롬프트(학습·실행 공통)."""
    msgs = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": instruction}]}]
    return proc.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False, enable_thinking=False)


def lr_lambda(warmup: int, iters: int, floor: float):
    """스텝 s(0부터)에서 최고 학습률에 곱할 값: 선형 warmup → cosine 으로 floor(= min_lr / lr)까지."""
    def f(s: int) -> float:
        if s < warmup:
            return (s + 1) / warmup
        t = min(1.0, (s - warmup) / max(1, iters - warmup))
        return floor + (1 - floor) * 0.5 * (1 + math.cos(math.pi * t))
    return f


def order(n: int, seed: int, pos: int) -> int:
    """전체 위치 pos(0부터)의 줄 번호. 에폭마다 (씨앗, 에폭) 으로 섞은 순열."""
    ep, k = divmod(pos, n)
    perm = list(range(n))
    random.Random(seed * 100003 + ep).shuffle(perm)
    return perm[k]


class Pages:
    """위치 start.. 의 쪽을 차례로 토큰화한다(DataLoader 일꾼에서 돈다). 너무 길면 {'skip': 길이}."""

    def __init__(self, proc, rows: list[dict], seed: int, start: int, max_len: int, total: int, max_pixels: int):
        self.proc, self.rows, self.seed, self.start, self.max_len, self.total = proc, rows, seed, start, max_len, total
        self.max_pixels = max_pixels
        self.eos = proc.tokenizer.convert_tokens_to_ids(IM_END)

    def __len__(self) -> int:
        return self.total

    def __getitem__(self, k: int) -> dict:
        r = self.rows[order(len(self.rows), self.seed, self.start + k)]
        return encode(self.proc, r, self.eos, self.max_len, self.max_pixels)


def encode(proc, r: dict, eos: int, max_len: int, max_pixels: int = MAX_PIXELS) -> dict:
    import torch
    from PIL import Image

    with Image.open(r["images"][0]) as im:
        img = im.convert("RGB")
    enc = proc(text=[prompt_text(proc, r["messages"][0]["content"])], images=[img], return_tensors="pt",
               max_pixels=max_pixels)
    ans = proc.tokenizer(r["messages"][1]["content"], add_special_tokens=False)["input_ids"] + [eos]
    n_prompt = enc["input_ids"].shape[1]
    n = n_prompt + len(ans)
    if n > max_len:
        return {"skip": n, "id": r["images"][0]}
    a = torch.tensor([ans], dtype=enc["input_ids"].dtype)
    batch = {}
    for key, v in enc.items():
        if key in ("input_ids", "attention_mask"):
            continue
        if torch.is_tensor(v) and v.dim() == 2 and v.shape[1] == n_prompt:  # 토큰마다 붙는 표시는 답 길이만큼 0 으로 늘린다
            v = torch.cat([v, torch.zeros((1, len(ans)), dtype=v.dtype)], 1)
        batch[key] = v
    ids = torch.cat([enc["input_ids"], a], 1)
    batch.update(input_ids=ids, attention_mask=torch.ones_like(ids))
    return {"batch": batch, "n_prompt": n_prompt, "n": n, "id": r["images"][0]}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help="기본 모델(bf16) 폴더")
    ap.add_argument("--data", required=True, help="sft 폴더(train.jsonl, valid.jsonl)")
    ap.add_argument("--output-path", required=True)
    ap.add_argument("--iters", type=int, required=True, help="옵티마이저 스텝 수")
    ap.add_argument("--learning-rate", type=float, default=1e-4)
    ap.add_argument("--warmup", type=int, default=50)
    ap.add_argument("--min-lr", type=float, default=1e-5)
    ap.add_argument("--weight-decay", type=float, default=0.0)
    ap.add_argument("--grad-accum", type=int, default=1)
    ap.add_argument("--max-grad-norm", type=float, default=1.0)
    ap.add_argument("--lora-rank", type=int, default=16)
    ap.add_argument("--lora-alpha", type=float, default=32)
    ap.add_argument("--lora-dropout", type=float, default=0.0)
    ap.add_argument("--max-seq-length", type=int, default=6400)
    ap.add_argument("--max-pixels", type=int, default=MAX_PIXELS, help="쪽 이미지 화소 상한(실행과 같게)")
    ap.add_argument("--seed", type=int, default=20)
    ap.add_argument("--save-every", type=int, default=500)
    ap.add_argument("--steps-per-eval", type=int, default=250)
    ap.add_argument("--val-batches", type=int, default=20)
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--init-adapter", help="이 어댑터 폴더(step_NNNNNNN)의 가중치로 시작(옵티마이저·일정은 새로)")
    ap.add_argument("--start-pos", type=int, default=0, help="순열에서 처음 쓸 위치(앞 실행의 끝 pos)")
    a = ap.parse_args()

    import torch
    from liger_kernel.transformers import LigerFusedLinearCrossEntropyLoss
    from peft import LoraConfig, get_peft_model, set_peft_model_state_dict
    from safetensors.torch import load_file
    from transformers import AutoModelForImageTextToText, AutoProcessor, BitsAndBytesConfig

    out = Path(a.output_path); out.mkdir(parents=True, exist_ok=True)
    log = open(out / "train_log.jsonl", "a")

    def emit(rec: dict) -> None:
        print(json.dumps(rec, ensure_ascii=False), flush=True)
        log.write(json.dumps(rec, ensure_ascii=False) + "\n"); log.flush()

    gib = lambda x: round(x / 2**30, 2)
    rows = [json.loads(l) for l in open(Path(a.data) / "train.jsonl")]
    vrows = [json.loads(l) for l in open(Path(a.data) / "valid.jsonl")]
    random.Random(0).shuffle(vrows)
    vrows = vrows[: a.val_batches]

    torch.manual_seed(a.seed); random.seed(a.seed)
    proc = AutoProcessor.from_pretrained(a.model)
    bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
                             bnb_4bit_compute_dtype=torch.bfloat16)
    t0 = time.time()
    model = AutoModelForImageTextToText.from_pretrained(a.model, quantization_config=bnb, dtype=torch.bfloat16,
                                                        device_map={"": 0}, attn_implementation="sdpa")
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()
    cfg = LoraConfig(r=a.lora_rank, lora_alpha=a.lora_alpha, lora_dropout=a.lora_dropout, task_type="CAUSAL_LM",
                     target_modules=TARGETS)
    model = get_peft_model(model, cfg)
    n_train = sum(p.numel() for p in model.parameters() if p.requires_grad)
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=a.learning_rate, weight_decay=a.weight_decay)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda(a.warmup, a.iters, a.min_lr / a.learning_rate))

    step, pos, skipped, oom = 0, a.start_pos, 0, 0
    resuming = a.resume and (out / "state.pt").exists()
    if a.init_adapter and not resuming:
        ini = json.loads((Path(a.init_adapter) / "adapter_config.json").read_text())
        if (ini["r"], ini["lora_alpha"]) != (a.lora_rank, a.lora_alpha):
            raise SystemExit(f"--init-adapter 의 rank/alpha {ini['r']}/{ini['lora_alpha']} ≠ {a.lora_rank}/{a.lora_alpha}")
        res = set_peft_model_state_dict(model, load_file(str(Path(a.init_adapter) / "adapter_model.safetensors")))
        if getattr(res, "unexpected_keys", None):
            raise SystemExit(f"--init-adapter 키가 맞지 않음: {res.unexpected_keys[:3]}")
        zero_b = [n for n, p in model.named_parameters() if "lora_B" in n and not p.detach().any()]
        if zero_b:  # 새로 만든 lora_B 는 0 이다: 남아 있으면 가중치가 다 들어가지 않은 것
            raise SystemExit(f"--init-adapter 를 받지 못한 층 {len(zero_b)}개: {zero_b[:2]}")
    if resuming:
        st = torch.load(out / "state.pt", map_location="cpu", weights_only=False)
        set_peft_model_state_dict(model, load_file(str(out / f"step_{st['step']:07d}" / "adapter_model.safetensors")))
        opt.load_state_dict(st["opt"]); sched.load_state_dict(st["sched"])
        step, pos, skipped, oom = st["step"], st["pos"], st.get("skipped", 0), st.get("oom", 0)
        random.setstate(st["rng"]["py"]); torch.set_rng_state(st["rng"]["cpu"]); torch.cuda.set_rng_state(st["rng"]["cuda"])
    emit({"event": "start", "step": step, "pos": pos, "rows": len(rows), "val": len(vrows), "trainable": n_train,
          "load_sec": round(time.time() - t0, 1), "mem_gb": gib(torch.cuda.memory_allocated()), "args": vars(a)})

    def save() -> None:
        d = out / f"step_{step:07d}"
        model.save_pretrained(d)
        tmp = out / "state.pt.tmp"
        torch.save({"step": step, "pos": pos, "skipped": skipped, "oom": oom, "opt": opt.state_dict(),
                    "sched": sched.state_dict(), "args": vars(a),
                    "rng": {"py": random.getstate(), "cpu": torch.get_rng_state(), "cuda": torch.cuda.get_rng_state()}}, tmp)
        os.replace(tmp, out / "state.pt")
        emit({"event": "save", "step": step, "pos": pos, "dir": str(d)})

    stop = {"sig": None}
    def on_signal(sig, _frame):
        stop["sig"] = sig
    signal.signal(signal.SIGTERM, on_signal); signal.signal(signal.SIGINT, on_signal)

    core = model.base_model.model
    lossf = LigerFusedLinearCrossEntropyLoss()

    def loss_of(item: dict):
        b = {k: v.to(0, non_blocking=True) for k, v in item["batch"].items()}
        n_prompt = item["n_prompt"]
        h = core.model(**b).last_hidden_state[:, n_prompt - 1:-1, :]
        tgt = b["input_ids"][:, n_prompt:]
        return lossf(core.lm_head.weight, h.reshape(-1, h.size(-1)), tgt.reshape(-1))

    def val_loss() -> float:
        model.eval(); tot = 0.0; cnt = 0
        eos = proc.tokenizer.convert_tokens_to_ids(IM_END)
        with torch.no_grad():
            for r in vrows:
                item = encode(proc, r, eos, a.max_seq_length, a.max_pixels)
                if "skip" in item:
                    continue
                try:
                    tot += float(loss_of(item)); cnt += 1
                except torch.cuda.OutOfMemoryError:
                    torch.cuda.empty_cache()
        model.train()
        return round(tot / max(cnt, 1), 4)

    total = (a.iters - step) * a.grad_accum * 2 + 1000  # 건너뛰는 쪽을 넉넉히 셈
    loader = torch.utils.data.DataLoader(Pages(proc, rows, a.seed, pos, a.max_seq_length, total, a.max_pixels), batch_size=None,
                                         num_workers=a.workers, prefetch_factor=4 if a.workers else None,
                                         persistent_workers=False)
    model.train()
    torch.cuda.reset_peak_memory_stats()
    micro, acc_loss, acc_tok, t_step = 0, 0.0, 0, time.time()
    for item in loader:
        pos += 1
        if "skip" in item:
            skipped += 1
            emit({"event": "skip_long", "pos": pos, "tokens": item["skip"], "image": item["id"]})
            continue
        try:
            loss = loss_of(item)
            (loss / a.grad_accum).backward()
        except torch.cuda.OutOfMemoryError:
            oom += 1; micro = 0; acc_loss = 0.0; acc_tok = 0
            opt.zero_grad(set_to_none=True)
            del item
            torch.cuda.empty_cache()
            emit({"event": "oom", "pos": pos, "step": step})
            continue
        micro += 1; acc_loss += float(loss); acc_tok += item["n"]
        if micro < a.grad_accum:
            continue
        gn = torch.nn.utils.clip_grad_norm_(params, a.max_grad_norm)
        opt.step(); sched.step(); opt.zero_grad(set_to_none=True)
        step += 1
        rec = {"step": step, "loss": round(acc_loss / micro, 4), "lr": float(f"{sched.get_last_lr()[0]:.3e}"),
               "tokens": acc_tok, "grad_norm": round(float(gn), 3), "sec": round(time.time() - t_step, 2),
               "peak_gb": gib(torch.cuda.max_memory_allocated()), "pos": pos, "skipped": skipped, "oom": oom}
        micro, acc_loss, acc_tok = 0, 0.0, 0
        if a.steps_per_eval and (step % a.steps_per_eval == 0 or step == a.iters):
            rec["val_loss"] = val_loss()
        emit(rec)
        if step % a.save_every == 0 or step == a.iters:
            save()
        if step >= a.iters:
            break
        if stop["sig"] is not None:
            if step % a.save_every:
                save()
            emit({"event": "stopped", "signal": int(stop["sig"]), "step": step})
            break
        t_step = time.time()
    emit({"event": "end", "step": step, "pos": pos, "skipped": skipped, "oom": oom})


if __name__ == "__main__":
    main()
