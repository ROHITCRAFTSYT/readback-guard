"""Seed v2 (generator v4): new variants keep exact labels and never touch benchmark sessions."""

import hashlib
import json
import random
from pathlib import Path

import pytest
from readback.normalize import canonical

from readback_guard.build import Example, _covered, _numbers, normalized
from readback_guard.schema import Verdict
from readback_guard.seed_v2 import (
    dev_session,
    drop_callsign,
    drop_designator,
    drop_element,
    numerals_copy,
    partial_frequency,
    partial_is_safe,
    variants,
)

DESIGNATORS = {"csa", "lufthansa"}
ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "data" / "seed-v2" / "manifest.json"
needs_seed = pytest.mark.skipif(not MANIFEST.exists(), reason="seed v2 not built")


def toks(text):
    return canonical(text)


def rng():
    return random.Random(0)


def test_drop_callsign_removes_only_the_callsign():
    ins = toks("csa seven two charlie descend flight level one two zero")
    rb = toks("descend flight level one two zero csa seven two charlie")
    assert drop_callsign(ins, rb, DESIGNATORS, rng()) == "descend flight level one two zero"
    assert drop_callsign(ins, toks("descend flight level one two zero"), DESIGNATORS, rng()) is None


def test_drop_designator_keeps_the_flight_number():
    ins = toks("lufthansa eight hotel hotel climb flight level three four zero")
    rb = toks("climb flight level three four zero lufthansa eight hotel hotel")
    out = drop_designator(ins, rb, DESIGNATORS, rng())
    assert out == "climb flight level three four zero eight hotel hotel"


def test_drop_element_drops_a_whole_element_and_needs_two():
    ins = toks("csa one descend flight level one two zero heading two seven zero")
    rb = toks("flight level one two zero heading two seven zero csa one")
    outs = {drop_element(ins, rb, DESIGNATORS, random.Random(s)) for s in range(20)}
    assert outs == {"heading two seven zero csa one", "flight level one two zero csa one"}
    single = toks("flight level one two zero csa one")
    assert drop_element(ins, single, DESIGNATORS, rng()) is None


def test_partial_frequency_keeps_a_readable_piece_of_the_echoed_frequency():
    ins = toks("csa one contact praha radar one two zero decimal two seven five")
    rb = toks("one two zero decimal two seven five csa one")
    outs = {partial_frequency(ins, rb, DESIGNATORS, random.Random(s)) for s in range(60)}
    assert outs == {
        "two zero two seven five csa one",
        "zero two seven five csa one",
        "two seven five csa one",
        "one two zero csa one",
    }
    # Read back without "decimal", as most pilots do, it still counts as the same frequency.
    bare = toks("one two zero two seven five csa one")
    assert partial_frequency(ins, bare, DESIGNATORS, rng()) is not None
    other = toks("one three zero decimal two seven five csa one")
    assert partial_frequency(ins, other, DESIGNATORS, rng()) is None


def test_partial_is_safe_rejects_near_misses_and_foreign_numbers():
    ins = "csa one descend flight level one two zero"
    assert partial_is_safe(ins, "flight level one two zero", DESIGNATORS)
    assert not partial_is_safe(ins, "flight level one three zero", DESIGNATORS)
    assert not partial_is_safe(ins, "flight level four four four", DESIGNATORS)


def real(ins, rb, session="APP-1"):
    meta = {"session": session, "source": "real"}
    return Example("train-abc-real", "train", normalized(ins), normalized(rb), Verdict("match"),
                   meta)  # fmt: skip


@pytest.mark.parametrize(
    "ins,rb",
    [
        (
            "lufthansa two hotel tango descend flight level one two zero squawk one four zero four",
            "descend flight level one two zero squawk one four zero four lufthansa two hotel tango",
        ),
        (
            "csa seven two charlie contact praha radar one two seven decimal eight two five",
            "one two seven decimal eight two five csa seven two charlie",
        ),
        (
            "csa one two three turn left heading two seven zero climb flight level three one zero",
            "left heading two seven zero climb three one zero csa one two three",
        ),
    ],
)
def test_variants_have_exact_labels(ins, rb):
    out = variants(real(ins, rb), DESIGNATORS, seed=7)
    assert len({e.id for e in out}) == len(out)
    assert len({e.readback for e in out}) == len(out)
    assert sum(e.meta["source"] == "planted" for e in out) >= 2
    for e in out:
        if e.label.verdict == "mismatch":
            err = e.label.errors[0]
            assert err.expected != err.heard
            if err.kind != "callsign":
                assert err.expected in "".join(canonical(e.instruction))
                assert err.heard in "".join(canonical(e.readback))
        else:
            assert (
                partial_is_safe(e.instruction, e.readback, DESIGNATORS)
                or e.meta["source"] == "real"
            )


def test_numerals_copy_keeps_every_digit():
    ex = real(
        "csa seven two charlie contact praha radar one two seven decimal eight two five",
        "one two seven decimal eight two five csa seven two charlie",
    )
    copy = numerals_copy(ex, 7)
    assert any(t.isdigit() and len(t) > 1 for t in copy.readback.replace(".", " ").split())
    digits = lambda text: [t for t in canonical(text) if t.isdigit()]  # noqa: E731
    assert digits(copy.readback) == digits(ex.readback)
    assert digits(copy.instruction) == digits(ex.instruction)
    assert copy.label == ex.label


def test_dev_split_is_stable_and_about_ten_percent():
    sessions = [f"APP-{i}" for i in range(2000)]
    share = sum(dev_session(s) for s in sessions) / len(sessions)
    assert 0.07 < share < 0.13
    assert [dev_session(s) for s in sessions] == [dev_session(s) for s in sessions]


def rows(rel):
    path = ROOT / "data" / rel
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


@needs_seed
def test_seed_v2_files_match_manifest():
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    for rel, digest in manifest["sha256"].items():
        data = (ROOT / "data" / "seed-v2" / rel).read_bytes()
        assert hashlib.sha256(data).hexdigest() == digest, rel


@needs_seed
def test_seed_v2_never_touches_benchmark_or_dev_sessions():
    train = rows("seed-v2/train.jsonl")
    dev = rows("seed-v2/dev.jsonl")
    train_sessions = {r["meta"]["session"] for r in train}
    assert not train_sessions & {r["meta"]["session"] for r in dev}
    texts = {(r["instruction"], r["readback"]) for r in train}
    for name in ("tower", "radar", "genuine"):
        bench = rows(f"bench/{name}.jsonl")
        assert not train_sessions & {r["meta"]["session"] for r in bench} or name == "genuine"
        assert not [r["id"] for r in bench if (r["instruction"], r["readback"]) in texts], name


@needs_seed
def test_seed_v2_labels_pass_the_audit():
    for r in rows("seed-v2/train.jsonl"):
        if r["meta"].get("noise"):
            continue
        ins, rb = canonical(r["instruction"]), canonical(r["readback"])
        if r["label"]["verdict"] == "mismatch":
            err = r["label"]["errors"][0]
            assert err["expected"] and err["heard"] and err["expected"] != err["heard"], r["id"]
            if err["kind"] != "callsign":
                assert err["expected"] in "".join(ins), r["id"]
                assert err["heard"] in "".join(rb), r["id"]
        elif r["meta"]["source"] == "partial":
            assert all(_covered(n, _numbers(ins)) for n in _numbers(rb)), r["id"]
