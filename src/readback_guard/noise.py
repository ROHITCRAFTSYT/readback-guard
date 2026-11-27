"""Transcription-style variation that never changes what a transmission means.

Real recognizer output differs from the corpus reference text in format and filler words, as
well as in actual misrecognitions. Only the first kind is generated here, so labels stay exact:
every transform keeps the sequence of digits, spelled letters and value keywords intact.
Recognition errors that change a digit would change the label, so they are left out.
"""

from __future__ import annotations

import random

from readback.normalize import DIGITS, ICAO_LETTERS

ICAO_SAY = {"nine": "niner", "three": "tree", "five": "fife"}
PLEASANTRIES = {
    "good", "day", "morning", "afternoon", "evening", "bye", "by", "goodbye", "thanks", "thank",
    "you", "hello", "servus", "ahoj", "nashledanou", "dekuji", "cheers", "please",
}  # fmt: skip
VERB_SLIPS = {
    "descend": "the send",
    "climb": "climbing",
    "contact": "contacting",
    "maintain": "maintaining",
    "turn": "turning",
    "cleared": "clear",
    "reduce": "reducing",
}
FILLERS = ("uh", "er", "ah", "uhm")
# Number words that change the value of a neighbouring digit word ("one hundred"), so a digit
# run next to one of them is never rewritten as numerals.
MAGNITUDES = {"hundred", "thousand"}
# Words that tell which element a value belongs to; never stuttered, so labels stay exact.
VALUE_KEYWORDS = {
    "level", "heading", "squawk", "qnh", "runway", "altitude", "speed", "feet", "knots",
    "decimal", "point", "flight",
}  # fmt: skip


def _is_digit_word(tok: str) -> bool:
    return tok in DIGITS or tok.isdigit()


def _protected(tok: str) -> bool:
    """Part of a number or a spelled callsign: no filler goes next to it, and it's never
    stuttered ("one thousand thousand" would read as a different altitude)."""
    return _is_digit_word(tok) or tok in ICAO_LETTERS or tok in MAGNITUDES or len(tok) == 1


def _numerals(tokens: list[str]) -> list[str]:
    """Write runs of spoken digits as numerals, the way recognizers do: "three one" -> "31"."""
    out: list[str] = []
    i = 0
    while i < len(tokens):
        if tokens[i] in DIGITS:
            j = i
            while j < len(tokens) and tokens[j] in DIGITS:
                j += 1
            near = {tokens[i - 1] if i else "", tokens[j] if j < len(tokens) else ""}
            if near & MAGNITUDES:
                out.extend(tokens[i:j])
            else:
                out.append("".join(DIGITS[t] for t in tokens[i:j]))
            i = j
        else:
            out.append(tokens[i])
            i += 1
    # "121 decimal 9" -> "121.9"
    merged: list[str] = []
    for tok in out:
        if (
            len(merged) >= 2
            and merged[-1] in ("decimal", "point")
            and merged[-2].isdigit()
            and tok.isdigit()
        ):
            merged[-2:] = [f"{merged[-2]}.{tok}"]
        else:
            merged.append(tok)
    return merged


def add_noise(
    text: str, rng: random.Random, strength: float = 1.0, numerals: bool | None = None
) -> str:
    """Apply a random mix of meaning-preserving transcription variations.

    `numerals` forces digit runs to be written as numerals (True) or kept as words (False);
    by default that is drawn at random like the other variations."""
    p = min(max(strength, 0.0), 1.0)
    toks = text.lower().split()

    toks = [ICAO_SAY[t] if t in ICAO_SAY and rng.random() < 0.5 * p else t for t in toks]
    toks = ["point" if t == "decimal" and rng.random() < 0.5 * p else t for t in toks]
    if rng.random() < 0.7 * p:
        toks = [t for t in toks if t not in PLEASANTRIES] or toks
    slipped: list[str] = []
    for t in toks:
        if t in VERB_SLIPS and rng.random() < 0.3 * p:
            slipped.extend(VERB_SLIPS[t].split())
        else:
            slipped.append(t)
    toks = slipped

    out: list[str] = []
    for i, t in enumerate(toks):
        prev = toks[i - 1] if i else ""
        # Fillers and stutters go only between unprotected words, never inside a digit run
        # or a spelled callsign.
        if not _protected(t) and not _protected(prev) and rng.random() < 0.08 * p:
            out.append(rng.choice(FILLERS))
        out.append(t)
        stutterable = not _protected(t) and t not in VALUE_KEYWORDS and len(t) > 2
        if stutterable and rng.random() < 0.05 * p:
            out.append(t)
    toks = out

    if (rng.random() < 0.4 * p) if numerals is None else numerals:
        toks = _numerals(toks)
    return " ".join(toks)
