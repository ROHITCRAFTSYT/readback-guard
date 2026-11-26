"""Load UWB-ATCC transcripts and split them by recording session, so no session is in both
the training data and the benchmark.

The published UWB-ATCC test split shares one session (TWR-34720N) with its train split. The
moonshine-ai session-disjoint split list drops that session from train; clips it doesn't list
are left out entirely.
"""

from __future__ import annotations

import csv
import hashlib
from dataclasses import dataclass
from pathlib import Path

from readback.datasets import Transcript, load_transcripts

HF = "https://huggingface.co/datasets"
FILES = {
    "uwb_atcc_test.parquet": f"{HF}/Jzuluaga/uwb_atcc/resolve/main/data/"
    "test-00000-of-00001-3a021115ca23c2a5.parquet",
    "uwb_atcc_train-00000-of-00002-4a9602acfde9f517.parquet": f"{HF}/Jzuluaga/uwb_atcc/resolve/"
    "main/data/train-00000-of-00002-4a9602acfde9f517.parquet",
    "uwb_atcc_train-00001-of-00002-91082fb03180a296.parquet": f"{HF}/Jzuluaga/uwb_atcc/resolve/"
    "main/data/train-00001-of-00002-91082fb03180a296.parquet",
    "uwb_atcc_splits.csv": f"{HF}/moonshine-ai/uwb-atcc-session-disjoint-splits/resolve/main/"
    "uwb_atcc_splits.csv",
}


def fetch(raw_dir: Path) -> None:
    import httpx

    raw_dir.mkdir(parents=True, exist_ok=True)
    for name, url in FILES.items():
        target = raw_dir / name
        if target.exists():
            continue
        tmp = target.with_suffix(target.suffix + ".part")
        with httpx.stream("GET", url, follow_redirects=True, timeout=120) as resp:
            resp.raise_for_status()
            with tmp.open("wb") as fh:
                for chunk in resp.iter_bytes():
                    fh.write(chunk)
        tmp.replace(target)


HELDOUT_PERCENT = 20  # share of train sessions kept out of training as the "radar" test set


def heldout_session(session: str) -> bool:
    """Deterministic, so the held-out sessions never change between builds."""
    return int(hashlib.sha1(session.encode()).hexdigest(), 16) % 100 < HELDOUT_PERCENT


def read_splits(path: Path) -> dict[str, tuple[str, str]]:
    """clip id -> (split, session). Splits: "tower" (the published UWB-ATCC test split, all
    tower traffic), "radar" (held-out approach/area sessions) and "train"."""
    out = {}
    with path.open(newline="", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            session = row["session"]
            if row["scored"] == "True":
                out[row["id"]] = ("tower", session)
            elif row["session_disjoint_train"] == "True":
                out[row["id"]] = ("radar" if heldout_session(session) else "train", session)
    return out


@dataclass(frozen=True)
class Corpus:
    splits: dict[str, list[Transcript]]
    sessions: dict[str, str]  # clip id -> recording session
    dropped: int  # clips in no split (the session shared between published train and test)


def load_uwb(raw_dir: Path) -> Corpus:
    missing = [n for n in FILES if not (raw_dir / n).exists()]
    if missing:
        raise FileNotFoundError(f"missing {missing} in {raw_dir}; run guard-build --fetch")
    assignment = read_splits(raw_dir / "uwb_atcc_splits.csv")
    out: dict[str, list[Transcript]] = {"train": [], "radar": [], "tower": []}
    sessions: dict[str, str] = {}
    dropped = 0
    for name in FILES:
        if not name.endswith(".parquet"):
            continue
        for t in load_transcripts(raw_dir / name, "uwb-atcc"):
            if t.id not in assignment:
                dropped += 1
                continue
            split, session = assignment[t.id]
            out[split].append(t)
            sessions[t.id] = session
    return Corpus(out, sessions, dropped)
