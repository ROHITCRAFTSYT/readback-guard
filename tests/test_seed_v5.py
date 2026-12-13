import json
from pathlib import Path

from readback.normalize import canonical

from readback_guard.build import Example
from readback_guard.schema import Verdict
from readback_guard.seed_v5 import extra_partials, partial_frequency_options

DESIGNATORS = set(
    json.loads((Path(__file__).parents[1] / "data" / "bench" / "designators.json").read_text())
)


def _real(ins: str, rb: str) -> Example:
    return Example(
        "train-abc-real", "train", ins, rb, Verdict("match"), {"session": "APP-x", "source": "real"}
    )


def test_options_drop_leading_digits_or_decimals():
    ins = canonical("contact vienna one three four decimal four four zero")
    rb = canonical("one three four four four zero thank you")
    options = partial_frequency_options(ins, rb, DESIGNATORS)
    assert "three four four four zero thank you" in options
    assert "one three four thank you" in options
    assert all("one three four four four zero" not in o for o in options)


def test_options_need_the_full_frequency_echoed():
    ins = canonical("contact vienna one three four decimal four four zero")
    rb = canonical("one three four four five zero thank you")
    assert partial_frequency_options(ins, rb, DESIGNATORS) == []


def test_extra_partials_pair_a_match_with_a_labelled_mismatch():
    real = _real(
        "aeroflot two seven three contact vienna one three four decimal four four zero",
        "one three four four four zero aeroflot two seven three thank you",
    )
    out = extra_partials(real, {real.readback}, DESIGNATORS, seed=7)
    matches = [e for e in out if e.label.verdict == "match"]
    mismatches = [e for e in out if e.label.verdict == "mismatch"]
    assert matches and mismatches
    assert all(
        e.label.errors and e.label.errors[0].expected != e.label.errors[0].heard for e in mismatches
    )
    assert len({e.readback for e in out}) == len(out)
    assert real.readback not in {e.readback for e in out}


def test_extra_partials_skip_forms_already_in_the_seed():
    real = _real(
        "swedestar zero five one contact ruzyne tower one one eight decimal one",
        "one one eight one swedestar zero five one",
    )
    seen = {real.readback, "one eight one swedestar zero five one"}
    out = extra_partials(real, seen, DESIGNATORS, seed=7)
    assert "one eight one swedestar zero five one" not in {e.readback for e in out}
