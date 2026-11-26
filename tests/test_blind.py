"""ATCO2 blind set: id parsing and pairing logic run everywhere; the local data check runs only
where data/blind/ exists (it's gitignored, so never in CI)."""

import hashlib
import json
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from readback_guard.blind import ATCO2_FILE, Clip, build_blind, candidates, load_atco2

ROOT = Path(__file__).resolve().parents[1]
BLIND = ROOT / "data" / "blind"
MANIFEST = ROOT / "data" / "bench" / "atco2-blind.manifest.json"


def clip(rec, ch, start, end, text):
    return Clip(f"atco2_test-set-1h_{rec}-{ch}__{start:06d}-{end:06d}", rec, ch, start / 100,
                end / 100, text)  # fmt: skip


def test_load_atco2_parses_recording_channel_and_offsets(tmp_path):
    ids = [
        "atco2_test-set-1h_XXXX_TEST_Radar_120_000MHz_20990101_120000-A__000000-000377",
        "not-an-atco2-id",
    ]
    pq.write_table(pa.table({"id": ids, "text": ["a", "b"]}), tmp_path / ATCO2_FILE)
    clips, unparsed = load_atco2(tmp_path)
    assert unparsed == 1
    c = clips[0]
    assert (c.recording, c.channel, c.start, c.end) == (
        "XXXX_TEST_Radar_120_000MHz_20990101_120000", "A", 0.0, 3.77)  # fmt: skip
    assert c.airport == "XXXX"


def test_candidates_pair_consecutive_channels_within_the_gap():
    rec = "XXXX_TEST_Radar_120_000MHz_20990101_120000"
    clips = [
        clip(rec, "A", 0, 377, "csa one two three descend flight level one two zero"),
        clip(rec, "B", 379, 685, "descend flight level one two zero csa one two three"),
        clip(rec, "B", 2000, 2300, "turn left heading two seven zero"),  # same channel next
        clip(rec, "A", 9000, 9300, "squawk one four zero four"),  # gap > 8 s from previous
    ]
    out = candidates(clips, set())
    assert len(out) == 1
    assert out[0]["instruction_clip"] == clips[0].id
    assert out[0]["readback_clip"] == clips[1].id
    assert out[0]["id"] == candidates(clips, set())[0]["id"]  # stable


def test_build_blind_applies_decisions_and_plants_errors():
    rec = "YYYY_TEST_Tower_118_000MHz_20990101_130000"
    clips = [
        clip(rec, "A", 0, 300, "swiss four two line up and wait runway two eight"),
        clip(rec, "B", 310, 600, "line up and wait runway two eight swiss four two"),
    ]
    cand = candidates(clips, {"swiss"})
    assert len(cand) == 1
    examples, pending = build_blind(cand, {}, {"swiss"}, 7, set())
    assert examples == [] and len(pending) == 1
    decisions = {cand[0]["id"]: {"decision": "match"}}
    examples, pending = build_blind(cand, decisions, {"swiss"}, 7, {clips[0].id})
    assert not pending
    verdicts = sorted(e.label.verdict for e in examples)
    assert verdicts == ["match", "mismatch"]
    assert all(e.meta["readback_blind_overlap"] for e in examples)
    excluded = build_blind(cand, {cand[0]["id"]: {"decision": "exclude"}}, {"swiss"}, 7, set())
    assert excluded == ([], [])


@pytest.mark.skipif(not MANIFEST.exists() or not (BLIND / "atco2.jsonl").exists(),
                    reason="local ATCO2 blind set not present")  # fmt: skip
def test_local_blind_files_match_the_committed_manifest():
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    for name, digest in manifest["sha256"].items():
        assert hashlib.sha256((BLIND / name).read_bytes()).hexdigest() == digest, name
