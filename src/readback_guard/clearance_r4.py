"""Clearance errors for R4: a frozen test set planted on real pairs, and a deterministic label
check for rows generated with Adaptive Data's Invent a Dataset.

Seed v2 holds no clearance errors (Visualize showed it). Here a clearance error is one of:

- wrong clearance: "line up" read back as "cleared for takeoff", "cleared for takeoff" read back
  as "line up and wait", or "hold short" read back as "cross";
- wrong runway inside a runway clearance (cleared to land / for takeoff, line up, hold short);
- wrong holding point or wrong direct-to waypoint.

The rules engine compares runway values across the whole runway family, so it can't see a wrong
clearance type on the right runway, and it reads no NATO-spelled holding points or waypoints.
`derive_label` adds those checks. A generated row is kept only when the label derived here agrees
with the generator's, and the derived label is the one trained on, so the labels stay exact.
"""

from __future__ import annotations

import random
from collections.abc import Iterable

from readback import rules
from readback.compare import compare
from readback.normalize import canonical, spoken

from readback_guard.build import Example, _action, _compact, noisy_copy, suspicious
from readback_guard.schema import Mismatch, Verdict

CLEARANCE_KINDS = ("cleared_to_land", "cleared_for_takeoff", "line_up", "hold_short", "direct_to")
RUNWAY_CLEARANCES = {"cleared_to_land", "cleared_for_takeoff", "line_up", "hold_short"}
SIDES = {"left": "L", "right": "R", "center": "C", "centre": "C"}
NATO = (
    "alfa bravo charlie delta echo foxtrot golf hotel india juliett kilo lima mike november "
    "oscar papa quebec romeo sierra tango uniform victor whiskey xray yankee zulu"
).split()
CROSS = {"cross", "crossing"}
MAX_TARGET = 8


def _parse(text: str, designators: set[str]):
    return rules.parse(text, designators)


def _find(toks: list[str], *words: str) -> int:
    n = len(words)
    for i in range(len(toks) - n + 1):
        if tuple(toks[i : i + n]) == words:
            return i
    return -1


SKIP = ("of", "to", "runway", "taxiway", "waypoint", "point", "holding")
KEYWORDS = {
    "runway",
    "cleared",
    "clear",
    "line",
    "lining",
    "hold",
    "holding",
    "proceed",
    "direct",
    "taxi",
    "cross",
    "crossing",
    "continue",
    "wind",
    "contact",
    "descend",
    "climb",
    "turn",
    "after",
    "behind",
    "via",
    "and",
    "request",
    "roger",
    "wilco",
    "affirm",
}
UNCERTAIN = "uncertain"


def _target(toks: list[str], start: int, names: bool = True) -> str:
    """The holding point or waypoint that starts at toks[start]: a run of spelled letters and
    digits ("l", "p r 9 1 3"), a runway ("runway 1 3 left") or, with names, a fix name and
    any digits after it ("vozd", "kiltan 5 0 7")."""
    j = start
    while j < len(toks) and toks[j] in SKIP:
        j += 1
    out: list[str] = []
    while j < len(toks) and len(out) < MAX_TARGET:
        t = toks[j]
        if t.isdigit() or (t.isalpha() and len(t) == 1):
            out.append(t.upper())
        elif t in SIDES and out and out[-1].isdigit():
            out.append(SIDES[t])
        elif names and not out and t.isalpha() and len(t) >= 3 and t not in KEYWORDS | {"the"}:
            out.append(t.upper())
            names = False
        else:
            break
        j += 1
    return "".join(out)


def _surface(toks: list[str], start: int) -> str:
    """ "taxiway" or "runway" when that word introduces the point at toks[start:]."""
    for t in toks[start : start + 3]:
        if t in ("taxiway", "runway"):
            return t
    return ""


def _hold_at(toks: list[str]) -> int:
    for words in (("hold", "short"), ("holding", "short")):
        if (i := _find(toks, *words)) >= 0:
            return i
    return -1


def hold_target(toks: list[str]) -> str:
    i = _hold_at(toks)
    return _target(toks, i + 2, names=False) if i >= 0 else ""


def direct_target(toks: list[str]) -> str:
    i = toks.index("direct") if "direct" in toks else -1
    return _target(toks, i + 1) if i >= 0 else ""


def runway_values(toks: list[str]) -> list[str]:
    """Every "runway <1-2 digits> [side]" in the text, as "13", "04L", "4L"."""
    out = []
    for i, t in enumerate(toks):
        if t != "runway":
            continue
        j, digits = i + 1, ""
        while j < len(toks) and toks[j].isdigit() and len(digits) < 2:
            digits += toks[j]
            j += 1
        if digits:
            side = SIDES.get(toks[j], "") if j < len(toks) else ""
            out.append(digits + side)
    return out


def leading_callsign(toks: list[str]) -> tuple[list[str], list[str]]:
    """(airline words, letters and digits) before the first keyword, or ([], []) when the
    instruction doesn't start with a callsign."""
    lead = []
    for t in toks:
        if t in KEYWORDS:
            break
        lead.append(t)
    airline = []
    for t in lead:
        if t.isdigit() or len(t) == 1:
            break
        airline.append(t)
    tail = lead[len(airline) :]
    if not airline or not tail or not all(t.isdigit() or len(t) == 1 for t in tail):
        return [], []
    return airline, tail


def _at(toks: list[str], seq: list[str]) -> int:
    n = len(seq)
    for i in range(len(toks) - n + 1):
        if toks[i : i + n] == seq:
            return i
    return -1


def callsign_error(ins_t: list[str], rb_t: list[str]) -> Mismatch | str | None:
    """Compare callsigns for airlines the rules engine doesn't know. UNCERTAIN when the
    readback's callsign can't be located with certainty."""
    airline, tail = leading_callsign(ins_t)
    if not airline:
        return UNCERTAIN
    if (i := _at(rb_t, airline)) >= 0:
        j = i + len(airline)
        heard = []
        while j < len(rb_t) and (rb_t[j].isdigit() or len(rb_t[j]) == 1) and len(heard) < 8:
            heard.append(rb_t[j])
            j += 1
        if heard == tail:
            return None
        if not heard:
            return UNCERTAIN
        return Mismatch("callsign", _compact(airline + tail), _compact(airline + heard))
    if (i := _at(rb_t, tail)) >= 0:
        before = rb_t[i - 1] if i else ""
        if before.isalpha() and len(before) >= 3 and before not in KEYWORDS | set(ins_t):
            return UNCERTAIN  # another airline's name before the digits
        return None  # abbreviated: the airline dropped
    return UNCERTAIN


def clearance_types(text: str, designators: set[str]) -> set[str]:
    toks = canonical(text)
    kinds = {it.kind for it in _parse(text, designators).items} & set(CLEARANCE_KINDS)
    if _takeoff_span(toks) is not None:
        kinds.add("cleared_for_takeoff")
    if _line_up_span(toks) is not None:
        kinds.add("line_up")
    if _find(toks, "cleared", "to", "land") >= 0 or _find(toks, "clear", "to", "land") >= 0:
        kinds.add("cleared_to_land")
    if _hold_at(toks) >= 0:
        kinds.add("hold_short")
    if "direct" in toks and direct_target(toks):
        kinds.add("direct_to")
    if CROSS & set(toks):
        kinds.add("cross")
    return kinds


def action_for(m: Mismatch, runway: str = "") -> str:
    rwy = f" runway {runway}" if runway else ""
    if m.kind == "line_up" and m.heard == "cleared for takeoff":
        return f"Negative, line up and wait{rwy}."
    if m.kind == "cleared_for_takeoff" and m.heard == "line up":
        return f"Negative, cleared for takeoff{rwy}."
    if m.kind == "hold_short" and m.heard == "cross":
        return f"Negative, hold short{rwy}."
    if m.kind == "hold_short" and not m.expected.isdigit():
        return f"Negative, hold short of {m.expected}."
    if m.kind == "direct_to":
        return f"Negative, direct {m.expected}."
    if m.kind in RUNWAY_CLEARANCES:
        return f"Negative, runway {m.expected}."
    return _action(m.kind, m.expected)


def _instructed_runway(ins_text: str, designators: set[str]) -> str:
    for it in _parse(ins_text, designators).items:
        if it.kind in RUNWAY_CLEARANCES | {"runway"} and it.value:
            return it.value.upper()
    values = runway_values(canonical(ins_text))
    return values[0] if values else ""


def type_errors(ins_types: set[str], rb_types: set[str]) -> list[Mismatch] | None:
    """Wrong-clearance errors. None when the readback holds a clearance this check can't
    place (the row is then unverifiable and dropped)."""
    errors = []
    extra = rb_types - ins_types - {"cross"}
    if "cleared_for_takeoff" in extra and "line_up" in ins_types:
        errors.append(Mismatch("line_up", "line up", "cleared for takeoff"))
        extra.discard("cleared_for_takeoff")
    if (
        "line_up" in extra
        and "cleared_for_takeoff" in ins_types
        and "cleared_for_takeoff" not in rb_types
    ):
        errors.append(Mismatch("cleared_for_takeoff", "cleared for takeoff", "line up"))
        extra.discard("line_up")
    if "cross" in rb_types and "hold_short" in ins_types and "hold_short" not in rb_types:
        errors.append(Mismatch("hold_short", "hold short", "cross"))
    if extra - {"direct_to"}:
        return None
    return errors


def _runway_kind(ins_types: set[str]) -> str:
    for kind in ("cleared_to_land", "cleared_for_takeoff", "line_up", "hold_short"):
        if kind in ins_types:
            return kind
    return "runway"


def _value_errors(
    ins_text: str, rb_text: str, ins_types: set[str], rb_types: set[str], designators: set[str]
) -> list[Mismatch] | None:
    """Wrong runway, holding point, waypoint or callsign. None when uncertain."""
    errors: list[Mismatch] = []
    ins_p, rb_p = _parse(ins_text, designators), _parse(rb_text, designators)
    rules_callsign = False
    for f in compare(ins_p, rb_p):
        if (
            f.severity != "error"
            or f.kind == "direct_to"
            or f.kind in RUNWAY_CLEARANCES | {"runway"}
        ):
            continue  # runways and points are checked below, with sides and spelled points
        if f.kind == "callsign":
            rules_callsign = True
            errors.append(
                Mismatch("callsign", _compact(f.expected.split()), _compact(f.heard.split()))
            )
        else:
            errors.append(Mismatch(f.kind, f.expected.upper(), f.heard.upper()))
    ins_t, rb_t = canonical(ins_text), canonical(rb_text)
    if not rules_callsign and not ins_p.callsign:  # an airline the rules engine doesn't know
        cs = callsign_error(ins_t, rb_t)
        if cs == UNCERTAIN:
            return None
        if cs is not None:
            errors.append(cs)
    ir, rr = runway_values(ins_t), runway_values(rb_t)
    if ir and rr and not set(ir) & set(rr):
        errors.append(Mismatch(_runway_kind(ins_types), ir[0], rr[0]))
    for kind, fn in (("hold_short", hold_target), ("direct_to", direct_target)):
        if kind not in ins_types or kind not in rb_types:
            continue
        a, b = fn(ins_t), fn(rb_t)
        if kind == "hold_short":
            sa = _surface(ins_t, _hold_at(ins_t) + 2)
            sb = _surface(rb_t, _hold_at(rb_t) + 2)
            if sa and sb and sa != sb:
                return None  # "taxiway kilo" read back as "runway kilo": no exact label
        if a and b and a != b and not (a[0].isdigit() and b[0].isdigit()):
            errors.append(Mismatch(kind, a, b))  # runways were compared above
    return errors


def derive_label(ins_text: str, rb_text: str, designators: set[str]) -> Verdict | None:
    """The exact label of a clearance exchange, or None when it can't be derived with
    certainty (no clearance in the instruction, more than one error, or an unplaceable item)."""
    ins_types = clearance_types(ins_text, designators)
    if not ins_types - {"cross"}:
        return None
    rb_types = clearance_types(rb_text, designators)
    found = type_errors(ins_types, rb_types)
    if found is None:
        return None
    values = _value_errors(ins_text, rb_text, ins_types, rb_types, designators)
    if values is None:
        return None
    errors = found + values
    if len(errors) > 1:
        return None
    if not errors:
        if suspicious(ins_text, rb_text, designators):
            return None  # a value the instruction never holds: not certainly a match
        return Verdict("match")
    m = errors[0]
    return Verdict("mismatch", (m,), action_for(m, _instructed_runway(ins_text, designators)))


def same_label(a: Verdict, b: Verdict) -> bool:
    """The generated label agrees with the derived one: same verdict and, for a mismatch, the
    same error element (runway clearances count as one family, as in scoring)."""
    if a.verdict != b.verdict:
        return False
    if a.verdict == "match":
        return True
    family = RUNWAY_CLEARANCES | {"runway"}
    ka = {e.kind for e in a.errors}
    kb = {e.kind for e in b.errors}
    return bool(ka & kb) or (bool(ka & family) and bool(kb & family))


# ---------------------------------------------------------------- planting on real pairs


def _replace(toks: list[str], start: int, n: int, new: list[str]) -> list[str]:
    return toks[:start] + new + toks[start + n :]


def _takeoff_span(toks: list[str]) -> tuple[int, int] | None:
    for words in (
        ("cleared", "for", "takeoff"),
        ("clear", "for", "takeoff"),
        ("cleared", "takeoff"),
        ("clear", "takeoff"),
    ):
        i = _find(toks, *words)
        if i >= 0:
            return i, len(words)
    return None


def _line_up_span(toks: list[str]) -> tuple[int, int] | None:
    for words in (("line", "up", "and", "wait"), ("lining", "up"), ("line", "up")):
        i = _find(toks, *words)
        if i >= 0:
            return i, len(words)
    return None


def plant_swap(ins: str, rb: str, designators: set[str]) -> tuple[str, Mismatch] | None:
    """Swap the clearance the pilot reads back for a different, dangerous one."""
    ins_types, rb_types = clearance_types(ins, designators), clearance_types(rb, designators)
    toks = canonical(rb)
    if "line_up" in rb_types and "cleared_for_takeoff" not in ins_types:
        span = _line_up_span(toks)
        if span and _takeoff_span(toks) is None:
            new = _replace(toks, span[0], span[1], ["cleared", "for", "takeoff"])
            return spoken(new), Mismatch("line_up", "line up", "cleared for takeoff")
    if "cleared_for_takeoff" in rb_types and "line_up" not in ins_types:
        span = _takeoff_span(toks)
        if span and _line_up_span(toks) is None:
            new = _replace(toks, span[0], span[1], ["line", "up", "and", "wait"])
            return spoken(new), Mismatch("cleared_for_takeoff", "cleared for takeoff", "line up")
    if "hold_short" in rb_types:
        i = _find(toks, "hold", "short")
        if i >= 0:
            new = _replace(toks, i, 2, ["cross"])
            return spoken(new), Mismatch("hold_short", "hold short", "cross")
    return None


def _runway_digits(toks: list[str], value: str) -> tuple[int, int] | None:
    digits = [c for c in value if c.isdigit()]
    for i in range(len(toks) - len(digits) + 1):
        if toks[i : i + len(digits)] == digits and (i == 0 or not toks[i - 1].isdigit()):
            end = i + len(digits)
            if end == len(toks) or not toks[end].isdigit():
                return i, len(digits)
    return None


def plant_runway(
    ins: str, rb: str, designators: set[str], rng: random.Random
) -> tuple[str, Mismatch] | None:
    """Change the runway the pilot reads back inside a runway clearance: the reciprocal digit
    swap (13 -> 31) when the digits differ, otherwise one digit changed (to a valid runway)."""
    ins_items = [it for it in _parse(ins, designators).items if it.kind in RUNWAY_CLEARANCES]
    rb_items = {it.kind: it.value for it in _parse(rb, designators).items}
    for it in ins_items:
        if not it.value or rb_items.get(it.kind, "").lower() != it.value.lower():
            continue
        toks = canonical(rb)
        span = _runway_digits(toks, it.value)
        if span is None:
            continue
        digits = toks[span[0] : span[0] + span[1]]
        if len(digits) == 2 and digits[0] != digits[1] and 1 <= int(digits[1] + digits[0]) <= 36:
            new_digits = [digits[1], digits[0]]
        else:
            options = []
            for pos in range(len(digits)):
                for d in "0123456789":
                    cand = digits.copy()
                    cand[pos] = d
                    if cand != digits and 1 <= int("".join(cand)) <= 36:
                        options.append(cand)
            if not options:
                continue
            new_digits = rng.choice(options)
        new = _replace(toks, span[0], span[1], new_digits)
        expected = "".join(digits)
        return spoken(new), Mismatch(it.kind, expected, "".join(new_digits))
    return None


def plant_point(
    ins: str, rb: str, designators: set[str], rng: random.Random
) -> tuple[str, Mismatch] | None:
    """Change a spelled holding point or waypoint letter in the readback."""
    toks = canonical(rb)
    for kind, phrase in (("hold_short", ("hold", "short")), ("direct_to", ("direct",))):
        i = _find(toks, *phrase)
        if i < 0:
            continue
        j = i + len(phrase)
        while j < len(toks) and toks[j] in ("of", "to"):
            j += 1
        if j < len(toks) and len(toks[j]) == 1 and toks[j].isalpha():
            letters = [c for c in "abcdefghjklmnpqrstuvwxyz" if c != toks[j]]
            new = toks.copy()
            new[j] = rng.choice(letters)
            fn = hold_target if kind == "hold_short" else direct_target
            a, b = fn(canonical(ins)), fn(new)
            if a and b and a != b:
                return spoken(new), Mismatch(kind, a, b)
    return None


def clearance_examples(
    real: Iterable[Example], designators: set[str], seed: int, split: str = "clearance"
) -> list[Example]:
    """Real pairs whose readback echoes a clearance, plus every clearance error that can be
    planted in them. Each planted example is checked by derive_label."""
    out: list[Example] = []
    for ex in sorted(real, key=lambda e: e.id):
        if ex.label.verdict != "match" or not ex.id.endswith("-real"):
            continue
        rb_types = clearance_types(ex.readback, designators) - {"cross"}
        ins_types = clearance_types(ex.instruction, designators)
        if not rb_types & ins_types:
            continue
        if derive_label(ex.instruction, ex.readback, designators) != Verdict("match"):
            continue  # the check itself must call the real readback correct
        stem = f"{split}-{ex.id.removesuffix('-real')}"
        meta = {**ex.meta, "from_set": ex.split}
        out.append(
            Example(
                f"{stem}-real",
                split,
                ex.instruction,
                ex.readback,
                ex.label,
                {**meta, "source": "real"},
            )
        )
        rng = random.Random(f"{seed}:clearance:{ex.id}")
        # Called in this order so the rng draws (and the frozen set) stay the same.
        planted = (
            ("swap", plant_swap(ex.instruction, ex.readback, designators)),
            ("runway", plant_runway(ex.instruction, ex.readback, designators, rng)),
            ("point", plant_point(ex.instruction, ex.readback, designators, rng)),
        )
        for how, got in planted:
            if got is None:
                continue
            mutated, m = got
            derived = derive_label(ex.instruction, mutated, designators)
            if derived is None or not same_label(derived, Verdict("mismatch", (m,))):
                continue
            label = Verdict(
                "mismatch", (m,), action_for(m, _instructed_runway(ex.instruction, designators))
            )
            out.append(
                Example(
                    f"{stem}-{how}",
                    split,
                    ex.instruction,
                    mutated,
                    label,
                    {**meta, "source": "planted", "error_type": f"clearance_{how}"},
                )
            )
    return out


def with_noise(examples: list[Example], seed: int) -> list[Example]:
    return [noisy_copy(e, seed) for e in examples]


# ---------------------------------------------------------------- frozen test set


def build_bench(root, seed: int) -> dict:
    """Write data/bench-r4/clearance(.jsonl, -noisy.jsonl) and a manifest; return the manifest."""
    import hashlib
    import json
    from pathlib import Path

    root = Path(root)
    designators = set(json.loads((root / "data" / "bench" / "designators.json").read_text()))
    real = []
    for name in ("tower", "radar"):
        path = root / "data" / "bench" / f"{name}.jsonl"
        real += [
            Example.from_dict(json.loads(line))
            for line in path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
    clean = clearance_examples(real, designators, seed)
    out = root / "data" / "bench-r4"
    out.mkdir(parents=True, exist_ok=True)
    manifest: dict = {"seed": seed, "built_from": ["tower", "radar"], "sha256": {}, "counts": {}}
    for name, rows in (("clearance", clean), ("clearance-noisy", with_noise(clean, seed))):
        text = "".join(json.dumps(e.to_dict(), ensure_ascii=False) + "\n" for e in rows)
        (out / f"{name}.jsonl").write_text(text, encoding="utf-8", newline="\n")
        manifest["sha256"][name] = hashlib.sha256(text.encode()).hexdigest()
        manifest["counts"][name] = {
            "examples": len(rows),
            "mismatch": sum(e.label.verdict == "mismatch" for e in rows),
        }
    (out / "manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8", newline="\n"
    )
    return manifest


if __name__ == "__main__":
    import json
    from pathlib import Path

    print(json.dumps(build_bench(Path(__file__).resolve().parents[2], seed=7), indent=2))


# ---------------------------------------------------------------- seed v4


def invent_examples(
    rows: Iterable[tuple[str, str, str]], designators: set[str]
) -> tuple[list[Example], dict]:
    """Invent rows (id, prompt "Controller: ...\\nPilot: ...", completion JSON) -> examples
    labelled by derive_label, keeping only rows where the generator's label agrees."""
    import re
    from collections import Counter

    from readback_guard.schema import parse_output

    stats: Counter = Counter()
    out: list[Example] = []
    seen: set[tuple[str, str]] = set()
    for rid, prompt, completion in rows:
        m = re.search(r"controller:\s*(.*?)\s*\n\s*pilot:\s*(.*)", prompt, re.I | re.S)
        gen = parse_output(completion)
        if not m or gen is None:
            stats["unparsed"] += 1
            continue
        ins, rb = (spoken(canonical(t.strip())) for t in m.groups())
        if (ins, rb) in seen:
            stats["duplicate"] += 1
            continue
        seen.add((ins, rb))
        derived = derive_label(ins, rb, designators)
        if derived is None:
            stats["underivable"] += 1
        elif not same_label(derived, gen):
            stats["disagree"] += 1
        else:
            stats["kept_" + derived.verdict] += 1
            kind = derived.errors[0].kind if derived.errors else ""
            out.append(
                Example(
                    f"invent-{rid}",
                    "train",
                    ins,
                    rb,
                    derived,
                    {"session": "invent", "source": "invent", "error_kind": kind},
                )
            )
    return out, dict(stats)


def build_seed_v4(root, csv_paths: list, seed: int, base: str = "seed-v3") -> dict:
    """Seed v4 = seed v3 (seed v2 through Adaptive Data, label-locked) + validated Invent
    clearance rows (clean, noisy and numerals copies). Written to data/seed-v4/ with a manifest."""
    import csv
    import hashlib
    import json
    from pathlib import Path

    from readback_guard.cli import adaption_rows
    from readback_guard.seed_v2 import numerals_copy

    root = Path(root)
    designators = set(json.loads((root / "data" / "bench" / "designators.json").read_text()))
    csv.field_size_limit(10**9)
    rows = []
    for path in csv_paths:
        for r in csv.DictReader(Path(path).open(encoding="utf-8")):
            prompt = r.get("enhanced_prompt") or ""
            rid = hashlib.sha1(prompt.encode()).hexdigest()[:10]
            rows.append((rid, prompt, r.get("enhanced_completion") or ""))
    examples, stats = invent_examples(rows, designators)
    bench = set()
    for name in ("tower", "radar", "genuine"):
        for line in (
            (root / "data" / "bench" / f"{name}.jsonl").read_text(encoding="utf-8").splitlines()
        ):
            r = json.loads(line)
            bench.add((r["instruction"], r["readback"]))
    examples = [e for e in examples if (e.instruction, e.readback) not in bench]
    copies = [c for e in examples for c in (e, noisy_copy(e, seed), numerals_copy(e, seed))]
    v2 = (root / "data" / base / "adaption-seed.jsonl").read_text(encoding="utf-8")
    new = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in adaption_rows(copies))
    out = root / "data" / "seed-v4"
    out.mkdir(parents=True, exist_ok=True)
    text = v2 + new
    (out / "adaption-seed.jsonl").write_text(text, encoding="utf-8", newline="\n")
    (out / "invent-clean.jsonl").write_text(
        "".join(json.dumps(e.to_dict(), ensure_ascii=False) + "\n" for e in examples),
        encoding="utf-8",
        newline="\n",
    )
    kinds: dict = {}
    for e in examples:
        k = e.meta["error_kind"] or "match"
        kinds[k] = kinds.get(k, 0) + 1
    manifest = {
        "seed": seed,
        "invent_validation": stats,
        "invent_kept_clean": len(examples),
        "invent_rows_with_copies": len(copies),
        "base": base,
        "base_rows": v2.count("\n"),
        "seed_v4_rows": text.count("\n"),
        "kept_by_kind": dict(sorted(kinds.items())),
        "sha256": hashlib.sha256(text.encode()).hexdigest(),
    }
    (out / "manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8", newline="\n"
    )
    return manifest
