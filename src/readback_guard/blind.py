"""A blind test set from a second corpus: ATCO2 (7 airports, a different transcription team).

ATCO2's 1-hour test set has no speaker roles, and most exchanges are split across files. A
clip id holds the frequency, the recording date and time, a speaker channel letter and the
clip's offsets: atco2_test-set-1h_<freq>_<date>_<time>-<channel>__<start>-<end>. Grouping by
recording and ordering by start time rebuilds each conversation; consecutive transmissions on
different channels are candidate instruction/readback pairs.

Channel letters don't say who the controller is, so every candidate is reviewed by hand:
is it a controller instruction followed by the pilot's readback, and does the readback hold a
genuine error? Confirmed pairs then get planted errors exactly like the UWB benchmark.

ATCO2's terms don't allow sharing derived data, so the candidates, the review decisions and
the built set stay in data/blind/ (gitignored). Only data/bench/atco2-blind.manifest.json,
with counts and SHA-256 hashes, is committed.
"""

from __future__ import annotations

import hashlib
import random
import re
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import pyarrow.parquet as pq
from readback import rules
from readback.clearance import READBACK_REQUIRED

from readback_guard.build import Example, _action, normalized, plant
from readback_guard.schema import Mismatch, Verdict

ATCO2_FILE = "atco2_1h_test.parquet"
ATCO2_URL = (
    "https://huggingface.co/datasets/Jzuluaga/atco2_corpus_1h/resolve/main/data/"
    "test-00000-of-00001-112f39d2f116a22b.parquet"
)
_ID = re.compile(r"^atco2_test-set-1h_(.+?)-([A-Z])__(\d+)-(\d+)$")
MAX_GAP = 8.0  # seconds between the end of the instruction and the start of the reply


@dataclass(frozen=True)
class Clip:
    id: str
    recording: str  # frequency + date + time, without the channel letter
    channel: str
    start: float
    end: float
    text: str

    @property
    def airport(self) -> str:
        return self.recording.split("_")[0]


def load_atco2(raw_dir: Path) -> tuple[list[Clip], int]:
    """Return (clips, number of ids that don't follow the pattern)."""
    rows = pq.read_table(raw_dir / ATCO2_FILE, columns=["id", "text"]).to_pylist()
    clips, unparsed = [], 0
    for row in rows:
        m = _ID.match(row["id"])
        if m is None:
            unparsed += 1
            continue
        clips.append(
            Clip(row["id"], m.group(1), m.group(2), int(m.group(3)) / 100,
                 int(m.group(4)) / 100, row["text"])
        )  # fmt: skip
    return clips, unparsed


def candidates(clips: list[Clip], designators: set[str]) -> list[dict]:
    """Consecutive transmissions on different channels where the first holds an item that
    must be read back. Sorted by id, so the review file is stable."""
    by_recording: dict[str, list[Clip]] = defaultdict(list)
    for c in clips:
        by_recording[c.recording].append(c)
    out = []
    for cs in by_recording.values():
        cs.sort(key=lambda c: c.start)
        for a, b in zip(cs, cs[1:], strict=False):
            if a.channel == b.channel or b.start - a.end > MAX_GAP:
                continue
            items = rules.parse(normalized(a.text), designators).items
            if not any(it.kind in READBACK_REQUIRED for it in items):
                continue
            out.append(
                {
                    "id": f"atco2-{hash_id(a.id + b.id):012x}",
                    "instruction_clip": a.id,
                    "readback_clip": b.id,
                    "airport": a.airport,
                    "instruction": normalized(a.text),
                    "readback": normalized(b.text),
                }
            )
    return sorted(out, key=lambda r: r["id"])


def hash_id(text: str) -> int:
    """Stable across runs (Python's hash() of str is salted per process)."""
    return int(hashlib.sha1(text.encode()).hexdigest()[:12], 16)


def build_blind(
    cands: list[dict], decisions: dict[str, dict], designators: set[str], seed: int,
    readback_seen: set[str],
) -> tuple[list[Example], list[dict]]:  # fmt: skip
    """Return (examples, candidates still awaiting a decision).

    Decisions: "match" (a correct readback), "genuine" (a real readback error, with errors),
    or "exclude" (not an instruction/readback pair, or too broken to label)."""
    examples, pending = [], []
    for c in cands:
        d = decisions.get(c["id"])
        if d is None:
            pending.append(c)
            continue
        if d["decision"] == "exclude":
            continue
        meta = {
            "session": c["instruction_clip"].split("__")[0],
            "airport": c["airport"],
            "instruction_clip": c["instruction_clip"],
            "readback_clip": c["readback_clip"],
            "source": "real",
            "reviewed": True,
            "readback_blind_overlap": bool(
                {c["instruction_clip"], c["readback_clip"]} & readback_seen
            ),
        }
        if d["decision"] == "genuine":
            errors = tuple(Mismatch(**e) for e in d["errors"])
            label = Verdict("mismatch", errors, d.get("action", ""))
            examples.append(
                Example(f"{c['id']}-real", "atco2", c["instruction"], c["readback"], label,
                        {**meta, "error_type": "genuine"})
            )  # fmt: skip
            continue
        examples.append(
            Example(f"{c['id']}-real", "atco2", c["instruction"], c["readback"],
                    Verdict("match"), meta)
        )  # fmt: skip
        rng = random.Random(f"{seed}:atco2:{c['id']}")
        planted = plant(c["instruction"], c["readback"], designators, rng)
        if planted is None:
            continue
        mutated, mismatch, how = planted
        label = Verdict("mismatch", (mismatch,), _action(mismatch.kind, mismatch.expected))
        examples.append(
            Example(f"{c['id']}-planted", "atco2", c["instruction"], mutated, label,
                    {**meta, "source": "planted", "error_type": how})
        )  # fmt: skip
    return sorted(examples, key=lambda e: e.id), pending
