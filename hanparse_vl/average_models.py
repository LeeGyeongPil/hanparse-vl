"""어댑터를 합친 모델 여럿의 가중치를 텐서마다 평균 낸다(모델 수프, D-043).

  python -m hanparse_vl.average_models --models <합친 모델 폴더> <합친 모델 폴더> [--weights 0.5 0.5] --out <폴더>

- 같은 원본에서 갈라진 실행(merge_lora 결과)끼리만 쓴다: 조각 파일 이름과 텐서 이름·모양이 모두 같아야 하고, 다르면 멈춘다.
- 텐서 하나씩 float32 로 가중 평균한 뒤 원래 dtype 으로 되돌린다(조각 하나 크기만큼만 메모리를 쓴다).
- 가중치가 아닌 파일(설정·토크나이저·처리기)은 첫 모델에서 복사하고, <out>/averaged_from.json 에 재료와 가중치를 적는다.
"""
from __future__ import annotations

import argparse, json, shutil
from pathlib import Path


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", required=True)
    ap.add_argument("--weights", nargs="*", type=float)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    import torch
    from safetensors import safe_open
    from safetensors.torch import save_file

    dirs = [Path(m) for m in a.models]
    w = a.weights or [1.0 / len(dirs)] * len(dirs)
    if len(w) != len(dirs) or abs(sum(w) - 1.0) > 1e-6:
        raise SystemExit("가중치는 모델 수만큼, 합이 1")
    shards = sorted(p.name for p in dirs[0].glob("*.safetensors"))
    for d in dirs[1:]:
        if sorted(p.name for p in d.glob("*.safetensors")) != shards:
            raise SystemExit(f"조각 파일이 다름: {d}")
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    n_tensors = 0
    for sh in shards:
        handles = [safe_open(str(d / sh), framework="pt") for d in dirs]
        keys = list(handles[0].keys())
        if any(sorted(h.keys()) != sorted(keys) for h in handles[1:]):
            raise SystemExit(f"텐서 이름이 다름: {sh}")
        meta = handles[0].metadata()
        res = {}
        for k in keys:
            ts = [h.get_tensor(k) for h in handles]
            if any(t.shape != ts[0].shape for t in ts[1:]):
                raise SystemExit(f"모양이 다름: {sh} {k}")
            if ts[0].is_floating_point():
                acc = sum(wi * t.to(torch.float32) for wi, t in zip(w, ts))
                res[k] = acc.to(ts[0].dtype).contiguous()
            else:
                res[k] = ts[0]
            n_tensors += 1
        save_file(res, str(out / sh), metadata=meta)
        print(f"[average] {sh}: {len(keys)} tensors", flush=True)
    for f in dirs[0].iterdir():
        if (f.is_file() and not f.name.endswith(".safetensors") and f.name != "merged_from.json"
                and not (out / f.name).exists()):
            shutil.copy(f, out / f.name)
    (out / "averaged_from.json").write_text(json.dumps({"models": [str(d) for d in dirs], "weights": w,
                                                         "tensors": n_tensors}, ensure_ascii=False, indent=1))
    print(f"[average] {len(dirs)} models -> {out} ({n_tensors} tensors)")


if __name__ == "__main__":
    main()
