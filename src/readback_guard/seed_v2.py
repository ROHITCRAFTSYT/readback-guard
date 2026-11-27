"""Seed v2 (generator v4): a larger, more varied training set for Readback-Guard r2.

It uses the same real pairs as seed v1 (UWB-ATCC training sessions only; pairs either check flags
stay out). The frozen v1 seed and the benchmark are untouched. From each real pair:

- the readback as spoken (match);
- one planted error per method that applies: anchored (twice, so a second element or the
  callsign can be hit), unanchored and transposition (mismatch, exact label);
- correct-but-partial readbacks (match). Pilots shorten readbacks, and an element left out is
  not a mismatch: the callsign dropped, the airline name dropped, one whole element dropped, or a
  frequency read back in part. Every number left must be a piece of an instruction number, and
  the near-miss check must find nothing.

Every example gets two noisy copies: the usual mix, and one with digits written as numerals.
10% of training sessions, by hash, are held out as `dev` for error analysis, so the benchmark
never has to be.
"""

from __future__ import annotations

import hashlib
import random
from collections import Counter

from readback.metrics import extract_callsign
from readback.normalize import canonical, spoken

from readback_guard.build import (
    KIND_AFTER,
    KIND_BEFORE,
    Example,
    _action,
    _covered,
    _digit_run,
    _numbers,
    _span,
    noisy_copy,
    plant_with,
    suspicious,
)
from readback_guard.noise import add_noise
from readback_guard.schema import Verdict

SEED_V2_VERSION = "4"
DEV_PERCENT = 10
PLANT_METHODS = ("anchored", "anchored", "unanchored", "transposition")

PARTIALS_PER_PAIR = 2
MIN_TOKENS = 2
MIN_PART = 3  # digits a partly read-back frequency keeps


def dev_session(session: str) -> bool:
    digest = hashlib.sha1(f"dev:{session}".encode()).hexdigest()
    return int(digest, 16) % 100 < DEV_PERCENT


def _callsign_span(toks: list[str], designators: set[str]) -> set[int]:
    return _span(toks, extract_callsign(toks, designators))


def _keep(toks: list[str]) -> str | None:
    """A shortened readback worth keeping: a few words and at least one digit left."""
    if len(toks) < MIN_TOKENS or not any(t.isdigit() for t in toks):
        return None
    return spoken(toks)


def drop_callsign(
    ins: list[str], rb: list[str], designators: set[str], rng: random.Random
) -> str | None:
    span = _callsign_span(rb, designators)
    return _keep([t for i, t in enumerate(rb) if i not in span]) if span else None


def drop_designator(
    ins: list[str], rb: list[str], designators: set[str], rng: random.Random
) -> str | None:
    """ "lufthansa eight hotel hotel" -> "eight hotel hotel"."""
    cs = extract_callsign(rb, designators)
    if not cs or len(cs) < 3 or cs[0] not in designators:
        return None
    start = min(_span(rb, cs))
    return _keep(rb[:start] + rb[start + 1 :])


def elements(rb: list[str], skip: set[int]) -> list[tuple[int, int]]:
    """[start, end) spans of whole elements: keyword + value ("flight level 3 4 0",
    "1 6 0 knots") or a frequency ("1 2 1 decimal 9"). Values inside `skip` are ignored."""
    spans = []
    i = 0
    while i < len(rb):
        if not rb[i].isdigit():
            i += 1
            continue
        a, b = _digit_run(rb, i)
        end = b
        frequency = b + 1 < len(rb) and rb[b] == "decimal" and rb[b + 1].isdigit()
        if frequency:
            end = _digit_run(rb, b + 1)[1]
        i = end
        if skip & set(range(a, end)):
            continue
        start = a
        if a > 0 and rb[a - 1] in KIND_BEFORE and rb[a - 1] != "decimal":
            start = a - 1
            if rb[start] == "level" and start > 0 and rb[start - 1] == "flight":
                start -= 1
        elif end < len(rb) and rb[end] in KIND_AFTER and rb[end] != "decimal":
            end += 1
        elif not frequency:
            continue  # a bare value: dropping it would leave nothing to tell what was dropped
        spans.append((start, end))
    return spans


def drop_element(
    ins: list[str], rb: list[str], designators: set[str], rng: random.Random
) -> str | None:
    spans = elements(rb, _callsign_span(rb, designators))
    if len(spans) < 2:
        return None
    a, b = rng.choice(spans)
    return _keep(rb[:a] + rb[b:])


def frequencies(ins: list[str]) -> list[tuple[str, str]]:
    """(integer part, decimals) of every frequency the controller gave ("1 2 0 decimal 2 7 5")."""
    out = []
    for k, tok in enumerate(ins):
        if tok == "decimal" and 0 < k < len(ins) - 1:
            if ins[k - 1].isdigit() and ins[k + 1].isdigit():
                a, _ = _digit_run(ins, k - 1)
                _, b = _digit_run(ins, k + 1)
                out.append(("".join(ins[a:k]), "".join(ins[k + 1 : b])))
    return out


def number_runs(rb: list[str]) -> list[tuple[int, int, str]]:
    """(start, end, digits) of each digit run, joined across "decimal"."""
    runs = []
    i = 0
    while i < len(rb):
        if not rb[i].isdigit():
            i += 1
            continue
        a, b = _digit_run(rb, i)
        while b + 1 < len(rb) and rb[b] == "decimal" and rb[b + 1].isdigit():
            b = _digit_run(rb, b + 1)[1]
        runs.append((a, b, "".join(t for t in rb[a:b] if t.isdigit())))
        i = b
    return runs


def partial_frequency(
    ins: list[str], rb: list[str], designators: set[str], rng: random.Random
) -> str | None:
    """Read an echoed frequency back in part, as pilots do: 120.275 read as "2 7 5", "0 2 7 5"
    or "1 2 0"; 118.1 as "1 8 1". The leading digits go, or the decimals do."""
    skip = _callsign_span(rb, designators)
    options = []
    for whole, decimals in frequencies(ins):
        digits = whole + decimals
        for a, b, run in number_runs(rb):
            if run != digits or skip & set(range(a, b)):
                continue
            # Drop leading digits, keeping enough to still read as a frequency.
            pieces = [list(digits[j:]) for j in range(1, len(digits) - MIN_PART + 1)]
            if len(whole) >= MIN_PART:
                pieces.append(list(whole))  # the integer part only
            options += [rb[:a] + piece + rb[b:] for piece in pieces]
    return _keep(rng.choice(options)) if options else None


PARTIALS = {
    "drop_callsign": drop_callsign,
    "drop_designator": drop_designator,
    "drop_element": drop_element,
    "partial_frequency": partial_frequency,
}


def partial_is_safe(ins: str, variant: str, designators: set[str]) -> bool:
    """A shortened readback still agrees with the instruction: every number in it is made of
    pieces of instruction numbers, and the near-miss and callsign checks find nothing."""
    sources = _numbers(canonical(ins))
    numbers = _numbers(canonical(variant))
    if any(not _covered(n, sources) for n in numbers):
        return False
    return not suspicious(ins, variant, designators)


def variants(real: Example, designators: set[str], seed: int) -> list[Example]:
    """The real pair plus its planted errors and partial readbacks (all clean text)."""
    rng = random.Random(f"{seed}:v4:{real.id}")
    stem = real.id.removesuffix("-real")
    out = [real]
    seen = {real.readback}
    for n, how in enumerate(PLANT_METHODS):
        got = plant_with(how, real.instruction, real.readback, designators, rng)
        if got is None or got[0] in seen:
            continue
        mutated, mismatch, error_type = got
        seen.add(mutated)
        label = Verdict("mismatch", (mismatch,), _action(mismatch.kind, mismatch.expected))
        meta = {**real.meta, "source": "planted", "error_type": error_type}
        out.append(Example(f"{stem}-planted{n}", real.split, real.instruction, mutated, label,
                           meta))  # fmt: skip
    rb = canonical(real.readback)
    # The rare kinds first (few readbacks can host them), then the callsign kinds in random order.
    callsign_kinds = ["drop_callsign", "drop_designator"]
    rng.shuffle(callsign_kinds)
    methods = ["partial_frequency", "drop_element", *callsign_kinds]
    kept = 0
    for how in methods:
        if kept == PARTIALS_PER_PAIR:
            break
        variant = PARTIALS[how](canonical(real.instruction), rb, designators, rng)
        if variant is None or variant in seen:
            continue
        if not partial_is_safe(real.instruction, variant, designators):
            continue
        seen.add(variant)
        kept += 1
        meta = {**real.meta, "source": "partial", "partial": how}
        out.append(Example(f"{stem}-{how}", real.split, real.instruction, variant,
                           Verdict("match"), meta))  # fmt: skip
    return out


def numerals_copy(example: Example, seed: int) -> Example:
    rng = random.Random(f"{seed}:numerals:{example.id}")
    return Example(
        f"{example.id}-numerals",
        example.split,
        add_noise(example.instruction, rng, numerals=True),
        add_noise(example.readback, rng, numerals=True),
        example.label,
        {**example.meta, "noise": True, "numerals": True},
    )


def build_v2(real: list[Example], designators: set[str], seed: int) -> dict[str, list[Example]]:
    """Split real training pairs into seed v2 train/dev examples (clean + both noisy copies)."""
    train: list[Example] = []
    dev: list[Example] = []
    for ex in sorted(real, key=lambda e: e.id):
        target = dev if dev_session(ex.meta["session"]) else train
        target += variants(ex, designators, seed)
    with_noise = [c for e in train for c in (e, noisy_copy(e, seed), numerals_copy(e, seed))]
    return {
        "train": with_noise,
        "dev": dev,
        "dev-noisy": [noisy_copy(e, seed) for e in dev],
    }


def counts(examples: list[Example]) -> dict:
    kinds = Counter(
        e.meta.get("error_type") or e.meta.get("partial") or e.meta.get("source")
        for e in examples
        if not e.meta.get("noise")
    )
    return {
        "examples": len(examples),
        "match": sum(e.label.verdict == "match" for e in examples),
        "mismatch": sum(e.label.verdict == "mismatch" for e in examples),
        "sessions": len({e.meta["session"] for e in examples}),
        "clean_by_type": dict(sorted(kinds.items())),
    }
