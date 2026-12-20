"""공개용 어댑터 묶음 만들기(허깅페이스 모델 저장소에 그대로 올릴 폴더, D-048).

  python -m hanparse_vl.release --adapter runs/e027/step_0005027 --out <폴더> [--base Qwen/Qwen3.5-4B]

- 어댑터 가중치(adapter_model.safetensors)를 복사하고, adapter_config.json 의 base_model_name_or_path 를 로컬
  경로 대신 허깅페이스 원본 이름(--base)으로 바꾼다.
- README.md 는 docs/model-card.md(카드가 거는 그림은 images/ 로 함께 복사), prompt_v4.txt 는 학습·평가에 쓴 지시문(bench.PROMPTS["v4"])이다.
- release_info.json: 원본 어댑터 경로 이름, 가중치 sha256, 원본 이름. 이미 있는 폴더에는 --force 없이 쓰지 않는다.
"""
from __future__ import annotations

import argparse, hashlib, json, shutil
from pathlib import Path


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--adapter", required=True, help="torch_train 이 저장한 step_NNNNNNN 폴더")
    ap.add_argument("--out", required=True)
    ap.add_argument("--base", default="Qwen/Qwen3.5-4B")
    ap.add_argument("--card", default="docs/model-card.md")
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()

    from .bench import PROMPTS

    src, out = Path(a.adapter), Path(a.out)
    if out.exists() and any(out.iterdir()) and not a.force:
        raise SystemExit(f"{out} 가 비어 있지 않음(--force 로 덮어씀)")
    out.mkdir(parents=True, exist_ok=True)
    w = src / "adapter_model.safetensors"
    cfg = json.loads((src / "adapter_config.json").read_text())
    shutil.copyfile(w, out / w.name)
    cfg["base_model_name_or_path"] = a.base
    (out / "adapter_config.json").write_text(json.dumps(cfg, ensure_ascii=False, indent=2) + "\n")
    shutil.copyfile(a.card, out / "README.md")
    for fig in ("goal.ko.png", "goal.en.png"):  # 모델 카드가 images/ 로 거는 그림
        (out / "images").mkdir(exist_ok=True)
        shutil.copyfile(Path(a.card).parent / "images" / fig, out / "images" / fig)
    (out / "prompt_v4.txt").write_text(PROMPTS["v4"] + "\n", encoding="utf-8")
    info = {"adapter": src.parent.name + "/" + src.name, "base": a.base, "sha256": sha256(out / w.name),
            "r": cfg.get("r"), "lora_alpha": cfg.get("lora_alpha")}
    (out / "release_info.json").write_text(json.dumps(info, ensure_ascii=False, indent=1) + "\n")
    print(json.dumps(info, ensure_ascii=False))


if __name__ == "__main__":
    main()
