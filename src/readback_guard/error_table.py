"""One table of every benchmark example and each model's answer, to explore in Visualize.

Only the UWB-ATCC sets and `genuine` go in. ATCO2's terms forbid sharing derived text, so any
ATCO2 or blind set is refused before a file is read.

  guard-errors <out.csv> [--sets tower,radar,...] [--model name=prediction-prefix ...]
"""

from __future__ import annotations

import argparse
import csv
import io
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
BENCH = ROOT / "data" / "bench"
PREDICTIONS = ROOT / "results" / "predictions"
SETS = ("tower", "radar", "tower-noisy", "radar-noisy", "genuine")
MODELS = {
    "rules": "rules-engine-readback-oct-2026",
    "base": "qwen3-5-4b-base-single-turn-kaggle",
    "r1": "readback-guard-r1-qwen3-5-4b-autoscientist-lora",
    "r2": "readback-guard-r2-qwen3-5-4b-autoscientist-lora-seed-v2",
}
FORBIDDEN = ("atco2", "blind")


def refuse_unshareable(sets: list[str], models: dict[str, str]) -> None:
    """Only the known UWB sets are allowed, so a renamed or misspelt ATCO2 set can't slip in."""
    for name in (*sets, *models.values()):
        if any(word in name.lower() for word in FORBIDDEN):
            raise ValueError(f"{name!r} is ATCO2-derived and must stay local")
    if unknown := [name for name in sets if name not in SETS]:
        raise ValueError(f"{unknown} are not shareable sets; allowed: {', '.join(SETS)}")


def outcome(gold: str, verdict: str | None) -> str:
    """TP/FN/FP/TN, with "unclear" counted as flagged and invalid output as not flagged."""
    flagged = verdict not in (None, "match")
    if gold == "match":
        return "FP" if flagged else "TN"
    return "TP" if flagged else "FN"


def read_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def predictions(prefix: str, name: str, ids: set[str], root: Path) -> dict[str, str | None]:
    path = root / f"{prefix}-{name}.jsonl"
    preds = {p["id"]: (p["pred"] or {}).get("verdict") for p in read_jsonl(path)}
    if missing := ids - preds.keys():
        raise ValueError(f"{path.name} has no answer for {len(missing)} examples")
    return preds


def build_rows(
    sets: list[str], models: dict[str, str], bench: Path = BENCH, preds_root: Path = PREDICTIONS
) -> list[dict]:
    refuse_unshareable(sets, models)
    rows = []
    for name in sets:
        examples = read_jsonl(bench / f"{name}.jsonl")
        ids = {ex["id"] for ex in examples}
        answers = {m: predictions(prefix, name, ids, preds_root) for m, prefix in models.items()}
        for ex in examples:
            label, meta = ex["label"], ex["meta"]
            row = {
                "id": ex["id"],
                "set": name,
                "noisy": name.endswith("-noisy"),
                "controller": ex["instruction"],
                "pilot": ex["readback"],
                "gold_verdict": label["verdict"],
                "error_kind": ";".join(e["kind"] for e in label["errors"]),
                "error_type": meta.get("error_type") or meta.get("source", ""),
                "expected": ";".join(e["expected"] for e in label["errors"]),
                "heard": ";".join(e["heard"] for e in label["errors"]),
            }
            for model, preds in answers.items():
                verdict = preds[ex["id"]]
                row[f"{model}_verdict"] = verdict or "invalid"
                row[f"{model}_outcome"] = outcome(label["verdict"], verdict)
            rows.append(row)
    return rows


def to_csv(rows: list[dict]) -> bytes:
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return buf.getvalue().encode("utf-8")


def parse_model(text: str) -> tuple[str, str]:
    name, sep, prefix = text.partition("=")
    if not sep or not name or not prefix:
        raise argparse.ArgumentTypeError(f"expected name=prefix, got {text!r}")
    return name, prefix


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("out", type=Path)
    ap.add_argument("--sets", default=",".join(SETS))
    ap.add_argument(
        "--model",
        type=parse_model,
        action="append",
        default=None,
        help="name=prediction-file-prefix (repeatable; default rules, base, r1, r2)",
    )
    args = ap.parse_args()
    models = dict(args.model) if args.model else MODELS
    try:
        rows = build_rows(list(dict.fromkeys(args.sets.split(","))), models)
    except ValueError as err:
        raise SystemExit(str(err)) from err
    args.out.write_bytes(to_csv(rows))
    print(f"{len(rows)} rows, {len(models)} models -> {args.out}")


if __name__ == "__main__":
    main()
