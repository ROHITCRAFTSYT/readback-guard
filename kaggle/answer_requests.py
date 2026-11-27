"""Answer exported guard-run requests on a Kaggle GPU.

Input: a requests.jsonl from `guard-run --system chat --export requests.jsonl`, attached as a
Kaggle dataset. Each line is {"key", "body"}, where body is the exact chat request
(model, messages, temperature, max_tokens and any extra fields such as chat_template_kwargs).
Output: /kaggle/working/responses.jsonl with {"key", "content"} lines for `guard-import`.

vLLM is tried first. If it can't run on this GPU (older GPUs or new architectures), the script
falls back to plain transformers generation. Both are greedy (temperature 0).

A fine-tuned LoRA adapter is named in the request as "adapter:<name>". Attach the adapter files
as a second dataset; the script finds the folder under /kaggle/input whose path contains <name>
and holds adapter_config.json, loads the base model that config names, and merges the adapter.
Adapter requests always use transformers.
"""

from __future__ import annotations

import json
import subprocess
import sys
from collections import defaultdict
from pathlib import Path

OUT = Path("/kaggle/working/responses.jsonl")
MAX_MODEL_LEN = 8192
BATCH = 8  # transformers fallback only


def load_requests() -> list[dict]:
    found = sorted(Path("/kaggle/input").rglob("requests.jsonl"))
    if not found:
        raise SystemExit("no requests.jsonl under /kaggle/input: attach the requests dataset")
    with found[0].open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def groups(rows: list[dict]) -> dict[tuple, list[dict]]:
    """Requests that share generation settings run together."""
    out: dict[tuple, list[dict]] = defaultdict(list)
    for r in rows:
        b = r["body"]
        kwargs = json.dumps(b.get("chat_template_kwargs") or {}, sort_keys=True)
        out[(b["model"], b["max_tokens"], kwargs)].append(r)
    return out


ADAPTER_PREFIX = "adapter:"


def find_adapter(name: str) -> Path:
    found = [
        p.parent
        for p in Path("/kaggle/input").rglob("adapter_config.json")
        if name in p.parent.as_posix()
    ]
    if len(found) != 1:
        raise RuntimeError(f"need exactly one adapter folder matching {name!r}, found {found}")
    return found[0]


def model_class(adapter: Path | None):
    """The class the adapter was trained on (its weight names follow that class's modules)."""
    import transformers

    config = adapter / "config.json" if adapter else None
    if config and config.exists():
        arch = json.loads(config.read_text(encoding="utf-8")).get("architectures", [None])[0]
        if arch and hasattr(transformers, arch):
            return getattr(transformers, arch)
    return transformers.AutoModelForCausalLM


def apply_adapter(model, adapter: Path):
    """Merge a LoRA adapter, failing loudly if its weights didn't land on the model."""
    # Kaggle's image ships torchao 0.10, which current peft refuses to import alongside.
    # Nothing here uses torchao, so remove it before peft is imported.
    pip = [sys.executable, "-m", "pip"]
    subprocess.run([*pip, "uninstall", "-y", "-q", "torchao"], check=False)
    subprocess.run([*pip, "install", "-q", "-U", "peft"], check=True)
    from peft import PeftModel

    model = PeftModel.from_pretrained(model, adapter)
    lora_b = [p for n, p in model.named_parameters() if "lora_B" in n]
    if not lora_b or any(float(p.abs().sum()) == 0 for p in lora_b):
        raise RuntimeError(f"adapter weights not applied ({len(lora_b)} lora_B tensors)")
    print(f"applied {len(lora_b)} lora_B tensors", flush=True)
    return model.merge_and_unload()


def load_model(model_id: str):
    """Return (tokenizer, model) for a hub id or an "adapter:<name>" LoRA, fp16 on the GPU."""
    import torch
    from transformers import AutoTokenizer

    adapter = None
    base_id = model_id
    if model_id.startswith(ADAPTER_PREFIX):
        adapter = find_adapter(model_id.removeprefix(ADAPTER_PREFIX))
        config = json.loads((adapter / "adapter_config.json").read_text(encoding="utf-8"))
        base_id = config["base_model_name_or_path"]
        print(f"adapter {adapter} on base {base_id}", flush=True)
    tok_source = adapter if adapter and (adapter / "tokenizer_config.json").exists() else base_id
    tok = AutoTokenizer.from_pretrained(tok_source, padding_side="left")
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = model_class(adapter).from_pretrained(
        base_id, torch_dtype=torch.float16, device_map="auto"
    )
    if adapter:
        model = apply_adapter(model, adapter)
    return tok, model.eval()


def with_vllm(rows: list[dict]) -> dict[str, str]:
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "vllm"], check=True)
    from vllm import LLM, SamplingParams

    answers: dict[str, str] = {}
    llms: dict[str, LLM] = {}
    for (model, max_tokens, kwargs), batch in groups(rows).items():
        if model not in llms:
            llms[model] = LLM(model=model, dtype="half", max_model_len=MAX_MODEL_LEN)
        params = SamplingParams(temperature=0, max_tokens=max_tokens)
        outs = llms[model].chat(
            [r["body"]["messages"] for r in batch],
            params,
            chat_template_kwargs=json.loads(kwargs),
        )
        for r, o in zip(batch, outs, strict=True):
            answers[r["key"]] = o.outputs[0].text
    return answers


def with_transformers(rows: list[dict]) -> dict[str, str]:
    import torch

    answers: dict[str, str] = {}
    # Adapters first, so a broken adapter shows up in minutes rather than after the base run.
    todo = sorted(groups(rows).items(), key=lambda g: not g[0][0].startswith(ADAPTER_PREFIX))
    for (model_id, max_tokens, kwargs), batch in todo:
        try:
            answers.update(generate(model_id, max_tokens, json.loads(kwargs), batch))
        except Exception as exc:  # noqa: BLE001 - keep the other models' answers
            print(f"{model_id} failed: {type(exc).__name__}: {exc}", flush=True)
        finally:
            torch.cuda.empty_cache()
    return answers


def generate(model_id: str, max_tokens: int, kwargs: dict, batch: list[dict]) -> dict[str, str]:
    import torch

    tok, model = load_model(model_id)
    prompts = [
        tok.apply_chat_template(
            r["body"]["messages"], tokenize=False, add_generation_prompt=True, **kwargs
        )
        for r in batch
    ]  # fmt: skip
    out: dict[str, str] = {}
    order = sorted(range(len(batch)), key=lambda i: len(prompts[i]))
    for start in range(0, len(order), BATCH):
        idx = order[start : start + BATCH]
        enc = tok([prompts[i] for i in idx], return_tensors="pt", padding=True).to(model.device)
        with torch.no_grad():
            gen = model.generate(**enc, max_new_tokens=max_tokens, do_sample=False)
        for i, seq in zip(idx, gen, strict=True):
            out[batch[i]["key"]] = tok.decode(
                seq[enc["input_ids"].shape[1] :], skip_special_tokens=True
            )
        print(f"{model_id}: {min(start + BATCH, len(order))}/{len(order)}", flush=True)
    return out


def main() -> None:
    rows = load_requests()
    print(f"{len(rows)} requests", flush=True)
    if any(r["body"]["model"].startswith(ADAPTER_PREFIX) for r in rows):
        answers = with_transformers(rows)
    else:
        try:
            answers = with_vllm(rows)
        except Exception as exc:  # noqa: BLE001 - any vLLM failure means: use the fallback
            print(f"vLLM failed ({type(exc).__name__}: {exc}); falling back to transformers")
            answers = with_transformers(rows)
    with OUT.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps({"key": r["key"], "content": answers.get(r["key"], "")}) + "\n")
    print(f"wrote {len(answers)} answers to {OUT}")


if __name__ == "__main__":
    main()
