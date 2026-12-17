"""PEFT LoRA 어댑터를 기본 모델(bf16)에 합쳐 한 폴더로 저장한다 — vllm_run 으로 평가하거나 공개할 때 (D-037).

  CUDA_VISIBLE_DEVICES= python -m hanparse_vl.merge_lora --model <bf16 모델 폴더> --adapter runs/e020/step_0003000 --out <출력 폴더>

- 학습은 4비트 NF4 기본 모델 위에서 했지만(QLoRA), 합치기는 원래 정밀도(bf16) 가중치에 한다. 학습 중인 GPU 를 쓰지 않도록
  CPU 에서 돈다(4B 기준 메모리 약 10GB, 몇 분).
- 처리기(processor)·토큰화 설정도 함께 저장해 출력 폴더 하나로 실행할 수 있게 한다.
"""
from __future__ import annotations

import argparse, json, os, shutil, time
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--adapter", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    import torch
    from peft import PeftModel
    from transformers import AutoModelForImageTextToText, AutoProcessor

    t0 = time.time()
    base = AutoModelForImageTextToText.from_pretrained(a.model, dtype=torch.bfloat16, device_map={"": "cpu"})
    model = PeftModel.from_pretrained(base, a.adapter).merge_and_unload()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(out, safe_serialization=True, max_shard_size="4GB")
    AutoProcessor.from_pretrained(a.model).save_pretrained(out)
    for f in Path(a.model).iterdir():  # 처리기 저장이 빠뜨리는 설정(preprocessor_config.json 등)은 원본에서 그대로
        if f.is_file() and f.suffix != ".safetensors" and f.name != "model.safetensors.index.json" \
                and not (out / f.name).exists():
            shutil.copy(f, out / f.name)
    (out / "merged_from.json").write_text(json.dumps({"model": a.model, "adapter": a.adapter}, ensure_ascii=False))
    print(f"[merge] {a.adapter} -> {out} in {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
