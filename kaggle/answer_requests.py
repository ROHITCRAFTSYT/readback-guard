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
        raise SystemExit(f"need exactly one adapter folder matching {name!r}, found {found}")
    return found[0]


def load_model(model_id: str):
    """Return (tokenizer, model) for a hub id or an "adapter:<name>" LoRA, fp16 on the GPU."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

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
    model = AutoModelForCausalLM.from_pretrained(
        base_id, torch_dtype=torch.float16, device_map="auto"
    )
    if adapter:
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, adapter).merge_and_unload()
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
    for (model_id, max_tokens, kwargs), batch in groups(rows).items():
        tok, model = load_model(model_id)
        prompts = [
            tok.apply_chat_template(
                r["body"]["messages"], tokenize=False, add_generation_prompt=True,
                **json.loads(kwargs),
            )
            for r in batch
        ]  # fmt: skip
        order = sorted(range(len(batch)), key=lambda i: len(prompts[i]))
        for start in range(0, len(order), BATCH):
            idx = order[start : start + BATCH]
            enc = tok([prompts[i] for i in idx], return_tensors="pt", padding=True).to(model.device)
            with torch.no_grad():
                gen = model.generate(**enc, max_new_tokens=max_tokens, do_sample=False)
            for i, seq in zip(idx, gen, strict=True):
                text = tok.decode(seq[enc["input_ids"].shape[1] :], skip_special_tokens=True)
                answers[batch[i]["key"]] = text
            print(f"{model_id}: {min(start + BATCH, len(order))}/{len(order)}", flush=True)
    return answers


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
