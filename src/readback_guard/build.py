"""Turn mined controller/pilot pairs into labelled examples.

Every example is a real controller transmission and a real pilot readback from UWB-ATCC. A
"mismatch" example has one error planted in the readback, so its label is exact:

- value: one digit of a value the pilot echoed is changed (Readback's inject_error)
- callsign: one character of the pilot's callsign is changed (Readback's inject_error)
- transposition: two different adjacent digits of an echoed value are swapped (31 -> 13), the
  classic real readback error

A "match" example is the readback as spoken. Corpus readbacks can hold genuine errors, so
untouched pairs that the rule-based comparator flags are set aside for hand review instead of
being labelled "match" automatically.
"""

from __future__ import annotations

import hashlib
import random
from collections.abc import Callable
from dataclasses import dataclass, field

from readback import rules
from readback.clearance import Clearance
from readback.compare import compare, same_callsign
from readback.metrics import extract_callsign
from readback.normalize import canonical, spoken
from readback.pairs import Pair, inject_error, mine_pairs

from readback_guard.noise import add_noise
from readback_guard.schema import Mismatch, Verdict

KIND_BEFORE = {
    "level": "flight_level",
    "heading": "heading",
    "squawk": "squawk",
    "qnh": "qnh",
    "runway": "runway",
    "altitude": "altitude",
    "speed": "speed",
    "decimal": "frequency",
}
KIND_AFTER = {"feet": "altitude", "knots": "speed", "decimal": "frequency"}
SAY = {
    "flight_level": "flight level",
    "altitude": "altitude",
    "heading": "heading",
    "speed": "speed",
    "squawk": "squawk",
    "qnh": "QNH",
    "runway": "runway",
    "frequency": "frequency",
}
# Controller wording that names the element of the value after it, when no item keyword does.
CUES = {
    "descend": "flight_level", "descending": "flight_level", "climb": "flight_level",
    "climbing": "flight_level", "maintain": "flight_level", "left": "heading",
    "right": "heading", "contact": "frequency", "monitor": "frequency",
    "frequency": "frequency", "takeoff": "runway", "land": "runway", "landing": "runway",
    "up": "runway", "short": "hold_short", "reduce": "speed", "increase": "speed",
}  # fmt: skip
CUE_SPAN = 4
# A cue word before one of these belongs to a callsign or another phrase ("speed bird one
# five seven" is a flight number, not a speed), so the search for a cue stops there.
STOP_CUES = {"bird"}
# Words discover_designators picks up that aren't airline telephony designators: ordinary
# phraseology, and ATC station names ("contact bratislava one two five ..." is a frequency).
NOT_AIRLINES = {
    "affirm", "by", "cend", "confirm", "day", "have", "in", "inbound", "ing", "it",
    "maintaining", "morning", "ne", "negative", "now", "rate", "reduce", "ree", "request",
    "squak", "squawking", "vel", "ven", "you", "bratislava", "praha", "prague", "munich",
    "vienna", "wien", "warsaw",
}  # fmt: skip
# anchored = Readback's inject_error (value next to a keyword, or callsign); unanchored = an
# echoed value with no keyword in the readback; transposition = two adjacent digits swapped.
PLANT_WEIGHTS = (0.45, 0.30, 0.25)


@dataclass(frozen=True)
class Example:
    id: str
    split: str  # "train", "radar" or "tower" (see corpus.read_splits)
    instruction: str
    readback: str
    label: Verdict
    meta: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {
            "id": self.id,
            "split": self.split,
            "instruction": self.instruction,
            "readback": self.readback,
            "label": self.label.to_dict(),
            "meta": self.meta,
        }

    @classmethod
    def from_dict(cls, data: dict) -> Example:
        return cls(
            data["id"],
            data["split"],
            data["instruction"],
            data["readback"],
            Verdict.from_dict(data["label"]),
            data.get("meta", {}),
        )


def _digit_run(toks: list[str], pos: int) -> tuple[int, int]:
    a = b = pos
    while a > 0 and toks[a - 1].isdigit():
        a -= 1
    while b < len(toks) and toks[b].isdigit():
        b += 1
    return a, b


def value_kind(toks: list[str], a: int, b: int) -> str:
    """Item kind of the digit run toks[a:b], from the keyword next to it."""
    before = toks[a - 1] if a > 0 else ""
    after = toks[b] if b < len(toks) else ""
    return KIND_BEFORE.get(before) or KIND_AFTER.get(after) or "runway"


def _compact(tokens: list[str] | None) -> str:
    return "".join(tokens or []).upper()


def _action(kind: str, expected: str) -> str:
    if kind == "callsign":
        return f"Callsign mismatch: the instruction was for {expected}. Confirm callsign."
    return f"Negative, {SAY.get(kind, kind)} {expected}."


def _label_planted(
    ins_text: str, original: str, mutated: str, designators: set[str]
) -> Mismatch | None:
    """Describe the difference between the original and the mutated readback."""
    before, after = canonical(original), canonical(mutated)
    if len(before) != len(after):
        return None
    diff = [i for i, (x, y) in enumerate(zip(before, after, strict=True)) if x != y]
    if not diff:
        return None
    cs_after = extract_callsign(after, designators)
    if cs_after:
        start = next(k for k in range(len(after)) if after[k : k + len(cs_after)] == cs_after)
        if start <= diff[0] < start + len(cs_after):
            cs_ins = extract_callsign(canonical(ins_text), designators)
            if not cs_ins:
                return None  # no callsign in the instruction to compare against
            return Mismatch("callsign", _compact(cs_ins), _compact(cs_after))
    a, b = _digit_run(before, diff[0])
    if not before[diff[0]].isdigit():
        return None
    return Mismatch(value_kind(before, a, b), "".join(before[a:b]), "".join(after[a:b]))


def transpose_error(ins_text: str, rb_text: str, rng: random.Random) -> tuple[str, dict] | None:
    """Swap two different adjacent digits of a value the pilot echoed ("3 1" -> "1 3")."""
    ins, rb = canonical(ins_text), canonical(rb_text)
    options = []
    i = 0
    while i < len(rb):
        if not rb[i].isdigit():
            i += 1
            continue
        a, b = _digit_run(rb, i)
        run = rb[a:b]
        kind_known = (a > 0 and rb[a - 1] in KIND_BEFORE) or (b < len(rb) and rb[b] in KIND_AFTER)
        echoed = any(ins[k : k + len(run)] == run for k in range(len(ins) - len(run) + 1))
        if b - a >= 2 and kind_known and echoed:
            options += [(k, a, b) for k in range(a, b - 1) if rb[k] != rb[k + 1]]
        i = b
    if not options:
        return None
    k, a, b = rng.choice(options)
    mutated = list(rb)
    mutated[k], mutated[k + 1] = mutated[k + 1], mutated[k]
    new_run = mutated[a:b]
    if any(ins[j : j + len(new_run)] == new_run for j in range(len(ins) - len(new_run) + 1)):
        return None  # the swapped value also appears in the instruction: unsafe label
    return spoken(mutated), {"type": "transposition"}


def _span(tokens: list[str], sub: list[str] | None) -> set[int]:
    if not sub:
        return set()
    for k in range(len(tokens) - len(sub) + 1):
        if tokens[k : k + len(sub)] == sub:
            return set(range(k, k + len(sub)))
    return set()


def _kind_at(ins: list[str], j: int, n: int) -> str | None:
    window = ins[max(0, j - CUE_SPAN) : j]
    after = ins[j + n] if j + n < len(ins) else ""
    if "wind" in window or after == "degrees":
        return None
    if after in KIND_AFTER:
        return KIND_AFTER[after]
    for word in reversed(window):
        if word in STOP_CUES:
            return None
        if word in KIND_BEFORE:
            return KIND_BEFORE[word]
        if word in CUES:
            return CUES[word]
    return None


def instruction_kind(
    ins: list[str], run: list[str], designators: set[str] | None = None
) -> str | None:
    """Element a value belongs to, read from the controller's wording around it ("turn left
    two seven zero" -> heading). None when the wording doesn't say, the value is wind or part
    of the callsign, or the value appears twice in different roles."""
    callsign = _span(ins, extract_callsign(ins, designators)) if designators else set()
    kinds = set()
    for j in range(len(ins) - len(run) + 1):
        if ins[j : j + len(run)] != run or callsign & set(range(j, j + len(run))):
            continue
        # The whole value must match, not part of a longer one ("zero two three" is not the
        # QNH "one zero two three").
        if (j > 0 and ins[j - 1].isdigit()) or (
            j + len(run) < len(ins) and ins[j + len(run)].isdigit()
        ):
            continue
        kinds.add(_kind_at(ins, j, len(run)))
    return kinds.pop() if len(kinds) == 1 else None


def unanchored_error(
    ins_text: str, rb_text: str, designators: set[str], rng: random.Random
) -> tuple[str, Mismatch] | None:
    """Change an echoed value that has no keyword next to it in the readback, as in "cleared
    takeoff three one" or "descending two five zero". Pilots shorten readbacks like this all
    the time; the element is labelled from the controller's wording instead."""
    ins, rb = canonical(ins_text), canonical(rb_text)
    callsign = extract_callsign(rb, designators) or []
    cs_start = next(
        (k for k in range(len(rb)) if callsign and rb[k : k + len(callsign)] == callsign), -1
    )
    in_callsign = set(range(cs_start, cs_start + len(callsign))) if cs_start >= 0 else set()
    options = []
    i = 0
    while i < len(rb):
        if not rb[i].isdigit():
            i += 1
            continue
        a, b = _digit_run(rb, i)
        i = b
        anchored = (a > 0 and rb[a - 1] in KIND_BEFORE) or (b < len(rb) and rb[b] in KIND_AFTER)
        if b - a < 2 or anchored or in_callsign & set(range(a, b)):
            continue
        if (kind := instruction_kind(ins, rb[a:b], designators)) is not None:
            options.append((a, b, kind))
    if not options:
        return None
    a, b, kind = rng.choice(options)
    mutated = list(rb)
    swaps = [k for k in range(a, b - 1) if rb[k] != rb[k + 1]]
    if swaps and rng.random() < 0.3:
        k = rng.choice(swaps)
        mutated[k], mutated[k + 1] = mutated[k + 1], mutated[k]
    else:
        k = rng.randrange(a, b)
        mutated[k] = rng.choice([d for d in "0123456789" if d != rb[k]])
    new_run = mutated[a:b]
    if any(ins[j : j + len(new_run)] == new_run for j in range(len(ins) - len(new_run) + 1)):
        return None
    return spoken(mutated), Mismatch(kind, "".join(rb[a:b]), "".join(new_run))


def plant(
    ins_text: str, rb_text: str, designators: set[str], rng: random.Random
) -> tuple[str, Mismatch, str] | None:
    """Plant one readback error. Returns (mutated readback, mismatch, error type) or None.

    The method is drawn at random; if it can't plant anything in this pair, the others are
    tried in turn."""
    methods = ["anchored", "unanchored", "transposition"]
    first = rng.choices(methods, weights=PLANT_WEIGHTS)[0]
    for how in [first] + [m for m in methods if m != first]:
        if (res := plant_with(how, ins_text, rb_text, designators, rng)) is not None:
            return res
    return None


def plant_with(
    how: str, ins_text: str, rb_text: str, designators: set[str], rng: random.Random
) -> tuple[str, Mismatch, str] | None:
    """Plant one error with one method: "anchored" (a value next to its keyword, or the
    callsign), "unanchored" or "transposition". None when the method can't apply here."""
    if how == "unanchored":
        res = unanchored_error(ins_text, rb_text, designators, rng)
        return None if res is None else (res[0], res[1], "unanchored")
    if how == "anchored":
        got = inject_error(ins_text, rb_text, designators, rng)
    else:
        got = transpose_error(ins_text, rb_text, rng)
    if got is None:
        return None
    mutated, info = got
    mismatch = _label_planted(ins_text, normalized(rb_text), mutated, designators)
    return None if mismatch is None else (mutated, mismatch, info["type"])


def normalized(text: str) -> str:
    return spoken(canonical(text))


def _rules_flags(parse: Callable[[str], Clearance], ins: str, rb: str) -> list[dict]:
    return [
        {"kind": f.kind, "expected": f.expected, "heard": f.heard, "type": f.type}
        for f in compare(parse(ins), parse(rb))
        if f.severity == "error"
    ]


def suspicious(ins_text: str, rb_text: str, designators: set[str]) -> list[dict]:
    """Signs of a genuine error the rules engine can miss: a value in the readback that the
    instruction never contains, or a callsign that isn't the instructed one."""
    ins, rb = canonical(ins_text), canonical(rb_text)
    out = []
    cs_ins, cs_rb = extract_callsign(ins, designators), extract_callsign(rb, designators)
    if cs_ins and cs_rb and not same_callsign(" ".join(cs_ins), " ".join(cs_rb)):
        out.append({"kind": "callsign", "expected": _compact(cs_ins), "heard": _compact(cs_rb),
                    "type": "callsign_disagrees"})  # fmt: skip
    sources = _numbers(ins)
    for prev, number in _numbers_with_context(rb):
        if prev in OWN_STATE or len(number) < 2:
            continue  # "leaving three four zero" reports the aircraft's own level
        if not _covered(number, sources) and (near := near_miss(number, sources)):
            out.append({"kind": "value", "expected": near, "heard": number,
                        "type": "near_miss"})  # fmt: skip
    return out


def near_miss(number: str, sources: list[str]) -> str | None:
    """An instruction number the readback number is one slip away from: same length, one
    digit different or two adjacent digits swapped ("370" for "320", "13" for "31")."""
    for s in sources:
        for k in range(len(s) - len(number) + 1):
            t = s[k : k + len(number)]
            diff = [i for i, (x, y) in enumerate(zip(t, number, strict=True)) if x != y]
            if len(diff) == 1:
                return t
            if (
                len(diff) == 2
                and diff[1] == diff[0] + 1
                and t[diff[0]] == number[diff[1]]
                and (t[diff[1]] == number[diff[0]])
            ):
                return t
    return None


# Words before a number the pilot reports about their own aircraft, not a readback.
OWN_STATE = {"leaving", "passing", "request", "requesting", "out"}


def _numbers_with_context(toks: list[str]) -> list[tuple[str, str]]:
    """Digit sequences with "decimal" dropped ("one three one decimal three five zero" ->
    "131350"), each with the word before it."""
    out, cur, prev = [], "", ""
    for i, tok in enumerate(toks):
        if tok.isdigit():
            if not cur:
                prev = toks[i - 1] if i else ""
            cur += tok
        elif tok in ("decimal", "point") and cur:
            continue
        else:
            if cur:
                out.append((prev, cur))
            cur = ""
    if cur:
        out.append((prev, cur))
    return out


def _numbers(toks: list[str]) -> list[str]:
    return [n for _, n in _numbers_with_context(toks)]


def _covered(number: str, sources: list[str]) -> bool:
    """Whether a readback number is made of pieces of the instruction's numbers. Pilots run
    values together ("one three three three nine zero three seven seven" = frequency 133.390
    + callsign 377) and drop leading digits ("three one three five zero" for 131.350). Each
    piece must be at least two digits long; one leftover digit at the end is allowed, for
    clips cut off mid-word."""
    pos = 0
    while pos < len(number):
        best = 0
        for length in range(len(number) - pos, 0, -1):
            piece = number[pos : pos + length]
            if any(piece in s for s in sources):
                best = length
                break
        if best >= 2 or (best == 1 and pos == len(number) - 1):
            pos += best
        else:
            return False
    return True


def _example_id(split: str, pair: Pair, variant: str) -> str:
    digest = hashlib.sha1(f"{pair.instruction.id}|{pair.readback.id}".encode()).hexdigest()[:10]
    return f"{split}-{digest}-{variant}"


def build_examples(
    transcripts: list,
    split: str,
    designators: set[str],
    seed: int,
    sessions: dict[str, str],
) -> tuple[list[Example], list[dict]]:
    """Return (examples, untouched pairs the rules engine flags, for review)."""
    parse = lambda text: rules.parse(text, designators)  # noqa: E731
    pairs = sorted(mine_pairs(transcripts, parse), key=lambda p: p.instruction.id)
    examples: list[Example] = []
    review: list[dict] = []
    for pair in pairs:
        # Both classes go through the same canonical -> spoken rendering, so the text format
        # can't give away which readbacks were edited.
        ins, rb = normalized(pair.instruction.text), normalized(pair.readback.text)
        base_meta = {
            "session": sessions[pair.instruction.id],
            "instruction_clip": pair.instruction.id,
            "readback_clip": pair.readback.id,
        }
        flags = _rules_flags(parse, ins, rb) + suspicious(ins, rb, designators)
        if flags:
            review.append(
                {
                    "id": _example_id(split, pair, "real"),
                    "instruction": ins,
                    "readback": rb,
                    "rules_findings": flags,
                    "meta": base_meta,
                }
            )
            continue
        examples.append(
            Example(
                _example_id(split, pair, "real"),
                split,
                ins,
                rb,
                Verdict("match"),
                {**base_meta, "source": "real"},
            )
        )
        rng = random.Random(f"{seed}:{pair.instruction.id}:{pair.readback.id}")
        planted = plant(ins, rb, designators, rng)
        if planted is None:
            continue
        mutated, mismatch, how = planted
        label = Verdict("mismatch", (mismatch,), _action(mismatch.kind, mismatch.expected))
        examples.append(
            Example(
                _example_id(split, pair, "planted"),
                split,
                ins,
                mutated,
                label,
                {**base_meta, "source": "planted", "error_type": how},
            )
        )
    return examples, review


def noisy_copy(example: Example, seed: int) -> Example:
    rng = random.Random(f"{seed}:noise:{example.id}")
    return Example(
        f"{example.id}-noisy",
        example.split,
        add_noise(example.instruction, rng),
        add_noise(example.readback, rng),
        example.label,
        {**example.meta, "noise": True},
    )
