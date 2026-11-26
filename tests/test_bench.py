"""The committed benchmark must match its manifest, and its splits must stay disjoint."""

import hashlib
import json
from pathlib import Path

import pytest

from readback_guard.corpus import heldout_session, read_splits

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "data" / "bench" / "manifest.json"
needs_bench = pytest.mark.skipif(not MANIFEST.exists(), reason="benchmark not built")


def rows(name):
    path = ROOT / "data" / name
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


@needs_bench
def test_committed_files_match_manifest():
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    for rel, digest in {**manifest["sha256"], **manifest["seed_sha256"]}.items():
        assert hashlib.sha256((ROOT / "data" / rel).read_bytes()).hexdigest() == digest, rel


@needs_bench
def test_benchmark_sessions_never_appear_in_training_seed():
    train = {r["meta"]["session"] for r in rows("seed/train.jsonl")}
    for name in ("tower", "radar"):
        bench = {r["meta"]["session"] for r in rows(f"bench/{name}.jsonl")}
        assert not bench & train, name


@needs_bench
def test_benchmark_texts_never_appear_in_training_seed():
    train = {(r["instruction"], r["readback"]) for r in rows("seed/train.jsonl")}
    for name in ("tower", "radar", "genuine"):
        overlap = [r["id"] for r in rows(f"bench/{name}.jsonl")
                   if (r["instruction"], r["readback"]) in train]  # fmt: skip
        assert not overlap, (name, overlap[:5])


def test_read_splits_and_holdout(tmp_path):
    csv = tmp_path / "s.csv"
    sessions = [f"APP-{i}" for i in range(200)]
    lines = [
        "id,session,scored,session_disjoint_train",
        "t1,TWR-1,True,False",
        "x,TWR-2,False,False",
    ]
    lines += [f"c{i},{s},False,True" for i, s in enumerate(sessions)]
    csv.write_text("\n".join(lines) + "\n", encoding="utf-8")
    splits = read_splits(csv)
    assert splits["t1"] == ("tower", "TWR-1")
    assert "x" not in splits
    radar = sum(splits[f"c{i}"][0] == "radar" for i in range(200))
    assert 20 <= radar <= 60  # ~20% of sessions
    assert all(heldout_session(s) == heldout_session(s) for s in sessions)
