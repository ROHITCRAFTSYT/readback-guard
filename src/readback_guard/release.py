"""Stage an AutoScientist LoRA download for release on Hugging Face and Kaggle.

The staged folder holds the adapter as evaluated, with its base model renamed to the public
checkpoint, the model card as README.md, the exact prompt instructions as prompt.txt, a sha256
manifest, and the Kaggle metadata. Nothing is uploaded here.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
from pathlib import Path

from readback_guard.schema import SYSTEM_PROMPT

PUBLIC_BASE = "Qwen/Qwen3.5-4B"
ROOT = Path(__file__).resolve().parents[2]
CARD = ROOT / "release" / "MODEL_CARD.md"
# The adapter itself plus the base tokenizer files AutoScientist shipped with it.
KEEP = (
    "adapter_model.safetensors",
    "chat_template.jinja",
    "preprocessor_config.json",
    "processor_config.json",
    "special_tokens_map.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "trainer_state.json",
)
KAGGLE_LICENCE = "CC BY-NC-SA 4.0"
SUBTITLE = "Checks ATC readbacks against the instruction: Qwen3.5-4B LoRA trained on Adaption"
OVERVIEW = "LoRA adapter (r64) for Qwen/Qwen3.5-4B. Load it with peft on top of the base model."


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def adapter_config(src: Path) -> dict:
    config = json.loads((src / "adapter_config.json").read_text(encoding="utf-8"))
    # AutoScientist names its private mirror of the base; point users at the public one.
    return {**config, "base_model_name_or_path": PUBLIC_BASE}


def kaggle_model(owner: str, slug: str, title: str, card: str) -> dict:
    return {
        "ownerSlug": owner,
        "title": title,
        "slug": slug,
        "subtitle": SUBTITLE,
        "isPrivate": True,
        "description": card,
        "publishTime": "",
        "provenanceSources": "",
    }


def kaggle_instance(owner: str, slug: str, instance: str, card: str) -> dict:
    return {
        "ownerSlug": owner,
        "modelSlug": slug,
        "instanceSlug": instance,
        "framework": "transformers",
        "overview": OVERVIEW,
        "usage": card,
        "licenseName": KAGGLE_LICENCE,
        "fineTunable": True,
        "trainingData": ["https://huggingface.co/datasets/Jzuluaga/uwb_atcc"],
        "modelInstanceType": "ExternalVariant",  # fine-tuned from a model outside Kaggle
        "baseModelInstanceId": 0,
        "externalBaseModelUrl": f"https://huggingface.co/{PUBLIC_BASE}",
    }


def strip_front_matter(card: str) -> str:
    """Kaggle shows the card as Markdown; the Hugging Face YAML header is noise there."""
    if card.startswith("---\n"):
        end = card.find("\n---\n", 4)
        if end != -1:
            return card[end + 5 :].lstrip()
    return card


def write(path: Path, text: str) -> None:
    """UTF-8 with LF endings on every OS: the prompt must match training byte for byte."""
    path.write_bytes(text.encode("utf-8"))


def dump(path: Path, data: dict) -> None:
    write(path, json.dumps(data, indent=2) + "\n")


def stage(src: Path, out: Path, owner: str, slug: str, title: str, instance: str) -> dict:
    missing = [name for name in ("adapter_config.json", *KEEP) if not (src / name).is_file()]
    if missing:
        raise FileNotFoundError(f"{src} is missing {', '.join(missing)}")
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(f"{out} is not empty")
    model_dir = out / "model"
    model_dir.mkdir(parents=True)
    for name in KEEP:
        shutil.copy2(src / name, model_dir / name)
    dump(model_dir / "adapter_config.json", adapter_config(src))
    write(model_dir / "prompt.txt", SYSTEM_PROMPT + "\n")
    card = CARD.read_text(encoding="utf-8")
    write(model_dir / "README.md", card)
    kaggle_card = strip_front_matter(card)
    # Kaggle uploads every file in the instance folder, so its metadata sits beside the weights.
    # The Hugging Face upload skips it.
    dump(
        model_dir / "model-instance-metadata.json",
        kaggle_instance(owner, slug, instance, kaggle_card),
    )
    (out / "kaggle-model").mkdir()
    dump(
        out / "kaggle-model" / "model-metadata.json",
        kaggle_model(owner, slug, title, kaggle_card),
    )
    manifest = {p.name: sha256(p) for p in sorted(model_dir.iterdir())}
    dump(out / "SHA256SUMS.json", manifest)
    return manifest


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("adapter", type=Path, help="unpacked AutoScientist adapter folder")
    ap.add_argument("out", type=Path, help="empty folder to stage the release in")
    ap.add_argument("--kaggle-owner", default="rohitcraftsyt")
    ap.add_argument("--slug", default="readback-guard-r2")
    ap.add_argument("--title", default="Readback-Guard r2")
    ap.add_argument("--instance", default="lora")
    args = ap.parse_args()
    manifest = stage(
        args.adapter, args.out, args.kaggle_owner, args.slug, args.title, args.instance
    )
    for name, digest in manifest.items():
        print(f"{digest}  {name}")


if __name__ == "__main__":
    main()
