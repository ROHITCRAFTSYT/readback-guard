"""Seed v5 (R5): seed v4 plus more correct-but-shortened frequency readbacks.

R4 learned to flag frequencies that pilots read back in part ("3 4 4 4 0" for 134.440) as wrong.
Seed v2 already has such readbacks, but at most two shortened forms per real pair, picked at
random. Seed v5 adds the other safe partial-frequency forms of each real training pair (match),
and pairs each one with a planted error inside the same shortened form (mismatch, exact label), so
the model learns where the line is rather than to accept any short number.

Only seed v2 `train` pairs are used: the dev sessions and the benchmark stay out.
"""

from __future__ import annotations

import json
import random
from pathlib import Path

from readback.normalize import canonical

from readback_guard.build import Example, _action, noisy_copy, plant_with
from readback_guard.schema import Verdict
from readback_guard.seed_v2 import (
    MIN_PART,
    _callsign_span,
    _keep,
    frequencies,
    number_runs,
    numerals_copy,
    partial_is_safe,
)

PER_PAIR = 2  # new shortened forms kept per real pair
PLANT_TRIES = ("anchored", "anchored", "unanchored", "transposition")


def partial_frequency_options(ins: list[str], rb: list[str], designators: set[str]) -> list[str]:
    """Every shortened form of each frequency the pilot echoed in full (canonical tokens in)."""
    skip = _callsign_span(rb, designators)
    out: list[str] = []
    for whole, decimals in frequencies(ins):
        digits = whole + decimals
        for a, b, run in number_runs(rb):
            if run != digits or skip & set(range(a, b)):
                continue
            pieces = [list(digits[j:]) for j in range(1, len(digits) - MIN_PART + 1)]
            if len(whole) >= MIN_PART:
                pieces.append(list(whole))
            for piece in pieces:
                kept = _keep(rb[:a] + piece + rb[b:])
                if kept and kept not in out:
                    out.append(kept)
    return out


def planted_frequency(ins: str, variant: str, designators: set[str], rng: random.Random):
    """A planted error in a shortened readback, preferring the frequency itself."""
    fallback = None
    for how in PLANT_TRIES:
        got = plant_with(how, ins, variant, designators, rng)
        if got is None:
            continue
        if got[1].kind == "frequency":
            return got
        fallback = fallback or got
    return fallback


def extra_partials(
    real: Example, seen: set[str], designators: set[str], seed: int
) -> list[Example]:
    """New shortened-frequency matches for one real pair, each with a planted twin."""
    rng = random.Random(f"{seed}:v5:{real.id}")
    stem = real.id.removesuffix("-real")
    options = [
        v
        for v in partial_frequency_options(
            canonical(real.instruction), canonical(real.readback), designators
        )
        if v not in seen and partial_is_safe(real.instruction, v, designators)
    ]
    rng.shuffle(options)
    out: list[Example] = []
    for n, variant in enumerate(options[:PER_PAIR]):
        seen.add(variant)
        meta = {**real.meta, "source": "partial", "partial": "partial_frequency_r5"}
        out.append(
            Example(
                f"{stem}-r5partial{n}",
                real.split,
                real.instruction,
                variant,
                Verdict("match"),
                meta,
            )
        )
        got = planted_frequency(real.instruction, variant, designators, rng)
        if got is None or got[0] in seen:
            continue
        mutated, mismatch, error_type = got
        seen.add(mutated)
        label = Verdict("mismatch", (mismatch,), _action(mismatch.kind, mismatch.expected))
        pmeta = {
            **real.meta,
            "source": "planted",
            "error_type": error_type,
            "partial": "partial_frequency_r5",
        }
        out.append(
            Example(f"{stem}-r5planted{n}", real.split, real.instruction, mutated, label, pmeta)
        )
    return out


def build_seed_v5(root, seed: int, base: str = "seed-v4") -> dict:
    """Write data/seed-v5/ (Adaption upload, the new clean examples, manifest)."""
    import hashlib
    from collections import Counter

    from readback_guard.cli import adaption_rows

    root = Path(root)
    designators = set(json.loads((root / "data" / "bench" / "designators.json").read_text()))
    train_path = root / "data" / "seed-v2" / "train.jsonl"
    lines = train_path.read_text(encoding="utf-8").splitlines()
    train = [Example.from_dict(json.loads(line)) for line in lines]
    clean = [e for e in train if not e.meta.get("noise")]
    seen_by_ins: dict[str, set[str]] = {}
    for e in clean:
        seen_by_ins.setdefault(e.instruction, set()).add(e.readback)
    real = sorted((e for e in clean if e.meta.get("source") == "real"), key=lambda e: e.id)
    new: list[Example] = []
    for r in real:
        new += extra_partials(r, seen_by_ins.setdefault(r.instruction, set()), designators, seed)
    copies = [c for e in new for c in (e, noisy_copy(e, seed), numerals_copy(e, seed))]
    base_text = (root / "data" / base / "adaption-seed.jsonl").read_text(encoding="utf-8")
    added = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in adaption_rows(copies))
    text = base_text + added
    out = root / "data" / "seed-v5"
    out.mkdir(parents=True, exist_ok=True)
    (out / "adaption-seed.jsonl").write_text(text, encoding="utf-8", newline="\n")
    (out / "r5-clean.jsonl").write_text(
        "".join(json.dumps(e.to_dict(), ensure_ascii=False) + "\n" for e in new),
        encoding="utf-8",
        newline="\n",
    )
    kinds = Counter(e.label.errors[0].kind if e.label.errors else "match" for e in new)
    manifest = {
        "seed": seed,
        "base": base,
        "base_rows": base_text.count("\n"),
        "real_pairs": len(real),
        "r5_clean": len(new),
        "r5_rows_with_copies": len(copies),
        "r5_by_kind": dict(sorted(kinds.items())),
        "seed_v5_rows": text.count("\n"),
        "sha256": hashlib.sha256(text.encode()).hexdigest(),
    }
    (out / "manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8", newline="\n"
    )
    return manifest
