"""The model's task: the prompt it gets, the JSON it must return, and how that JSON is read."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field

from readback.clearance import KINDS
from readback.normalize import canonical

# "unclear" is the safe answer when a value can't be checked; the scorer counts it as flagged.
VERDICTS = ("match", "mismatch", "unclear")
ERROR_KINDS = (*KINDS, "callsign")

SYSTEM_PROMPT = (
    """\
You check air traffic control readbacks. You get one controller transmission and the pilot's \
readback of it. Transcripts can contain speech-recognition noise: fillers, stutters, ICAO \
pronunciations (niner, tree, fife), numerals or spelled-out digits, dropped pleasantries.

Compare every safety-critical element the pilot read back with what the controller said: \
callsign, flight level, altitude, heading, speed, squawk, frequency, QNH, runway, and \
landing, take-off, line-up and hold-short clearances.

Return only a JSON object:
{"verdict": "match" | "mismatch" | "unclear",
 "errors": [{"kind": <element>, "expected": <controller value>, "heard": <pilot value>}],
 "action": <what the controller should say, or "">}

Rules:
- "mismatch" when the pilot read back a different value or callsign than the controller said.
- "match" only when every element the pilot read back agrees. An element the pilot left out \
is not a mismatch.
- "unclear" when a safety-critical value can't be checked; never guess.
- Never invent a value that neither transmission contains.
- Write values as digits or letters, e.g. "1404", "121.9", "CSA1DZ".
- kind is one of: """
    + ", ".join(ERROR_KINDS)
    + "."
)


def user_prompt(instruction: str, readback: str) -> str:
    return f"Controller: {instruction}\nPilot: {readback}"


def seed_prompt(instruction: str, readback: str) -> str:
    """The single-turn prompt the Adaption seed is trained on: instructions, then the pair."""
    return f"{SYSTEM_PROMPT}\n\n{user_prompt(instruction, readback)}"


@dataclass(frozen=True)
class Mismatch:
    kind: str
    expected: str
    heard: str


@dataclass(frozen=True)
class Verdict:
    verdict: str
    errors: tuple[Mismatch, ...] = field(default_factory=tuple)
    action: str = ""

    def __post_init__(self) -> None:
        if self.verdict not in VERDICTS:
            raise ValueError(f"unknown verdict {self.verdict!r}")

    @property
    def flagged(self) -> bool:
        return self.verdict != "match"

    def to_dict(self) -> dict:
        return {
            "verdict": self.verdict,
            "errors": [e.__dict__ for e in self.errors],
            "action": self.action,
        }

    @classmethod
    def from_dict(cls, data: dict) -> Verdict:
        errors = tuple(
            Mismatch(str(e.get("kind", "")), str(e.get("expected", "")), str(e.get("heard", "")))
            for e in data.get("errors") or []
            if isinstance(e, dict)
        )
        return cls(str(data["verdict"]), errors, str(data.get("action") or ""))

    def render(self) -> str:
        """The exact completion text a fine-tuned model is trained to produce."""
        return json.dumps(self.to_dict(), ensure_ascii=False, separators=(", ", ": "))


_FENCE = re.compile(r"```(?:json)?\s*(.*?)```", re.DOTALL)


def _first_object(text: str) -> str | None:
    start = text.find("{")
    while start != -1:
        depth, in_str, escape = 0, False, False
        for i in range(start, len(text)):
            ch = text[i]
            if in_str:
                escape = ch == "\\" and not escape
                if ch == '"' and not escape:
                    in_str = False
                continue
            if ch == '"':
                in_str = True
            elif ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    return text[start : i + 1]
        start = text.find("{", start + 1)
    return None


def parse_output(text: str) -> Verdict | None:
    """Read a model response. Returns None when it holds no valid verdict object."""
    text = re.sub(r"<think>.*?</think>", "", text or "", flags=re.DOTALL)
    if m := _FENCE.search(text):
        text = m.group(1)
    raw = _first_object(text)
    if raw is None:
        return None
    try:
        data = json.loads(raw)
        verdict = str(data.get("verdict", "")).strip().lower()
        return Verdict.from_dict({**data, "verdict": verdict})
    except (json.JSONDecodeError, ValueError, KeyError, AttributeError, TypeError):
        return None


def norm_value(value: str) -> str:
    """Canonical compact form for comparing values: "FL 120" / "one two zero" -> "fl120"/"120"."""
    return "".join(canonical(value))
