import json
import random
from pathlib import Path

import pytest

from readback_guard.clearance_r4 import (
    derive_label,
    plant_runway,
    plant_swap,
    same_label,
)
from readback_guard.schema import Mismatch, Verdict

ROOT = Path(__file__).resolve().parents[1]
DESIGNATORS = set(json.loads((ROOT / "data" / "bench" / "designators.json").read_text()))

LINE_UP = "csa nine five six line up and wait runway one three"
TAKEOFF = "csa nine five six runway one three cleared for takeoff wind one five zero degrees"


def test_correct_readback_is_a_match():
    label = derive_label(TAKEOFF, "cleared for takeoff runway one three csa nine five six",
                         DESIGNATORS)  # fmt: skip
    assert label == Verdict("match")


def test_takeoff_read_back_when_told_line_up():
    label = derive_label(LINE_UP, "cleared for takeoff runway one three csa nine five six",
                         DESIGNATORS)  # fmt: skip
    assert label.verdict == "mismatch"
    assert label.errors == (Mismatch("line_up", "line up", "cleared for takeoff"),)
    assert label.action == "Negative, line up and wait runway 13."


def test_line_up_read_back_when_cleared_for_takeoff():
    label = derive_label(TAKEOFF, "line up and wait runway one three csa nine five six",
                         DESIGNATORS)  # fmt: skip
    assert label.errors == (Mismatch("cleared_for_takeoff", "cleared for takeoff", "line up"),)


def test_wrong_runway_inside_a_clearance():
    label = derive_label(TAKEOFF, "cleared for takeoff runway three one csa nine five six",
                         DESIGNATORS)  # fmt: skip
    assert label.errors == (Mismatch("cleared_for_takeoff", "13", "31"),)
    assert label.action == "Negative, runway 13."


def test_cross_read_back_when_told_hold_short():
    label = derive_label("csa nine five six hold short of runway one three",
                         "crossing runway one three csa nine five six", DESIGNATORS)  # fmt: skip
    assert label.errors == (Mismatch("hold_short", "hold short", "cross"),)


def test_wrong_waypoint():
    label = derive_label("csa nine five six proceed direct to papa romeo nine one three",
                         "direct papa romeo nine two three csa nine five six",
                         DESIGNATORS)  # fmt: skip
    assert label.errors == (Mismatch("direct_to", "PR913", "PR923"),)


def test_two_errors_cannot_be_labelled():
    assert derive_label(LINE_UP, "cleared for takeoff runway three one csa four four four",
                        DESIGNATORS) is None  # fmt: skip


def test_no_clearance_in_instruction_is_out_of_scope():
    assert derive_label("csa nine five six descend flight level one two zero",
                        "descend one two zero csa nine five six", DESIGNATORS) is None  # fmt: skip


@pytest.mark.parametrize(
    "rb",
    [
        "line up and wait runway one three csa nine five six",
        "cleared for takeoff runway one three csa nine five six",
    ],
)
def test_planted_swap_is_derived_back(rb):
    ins = LINE_UP if rb.startswith("line") else TAKEOFF
    mutated, m = plant_swap(ins, rb, DESIGNATORS)
    assert same_label(derive_label(ins, mutated, DESIGNATORS), Verdict("mismatch", (m,)))


def test_planted_runway_is_a_valid_runway():
    mutated, m = plant_runway(TAKEOFF, "cleared for takeoff runway one three csa nine five six",
                              DESIGNATORS, random.Random(1))  # fmt: skip
    assert (m.expected, m.heard) == ("13", "31")
    assert "three one" in mutated


def test_same_label_treats_runway_family_as_one():
    a = Verdict("mismatch", (Mismatch("runway", "13", "31"),))
    b = Verdict("mismatch", (Mismatch("cleared_for_takeoff", "13", "31"),))
    assert same_label(a, b)
    assert not same_label(a, Verdict("match"))
