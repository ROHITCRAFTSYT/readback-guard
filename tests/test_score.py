import pytest

from readback_guard.build import Example
from readback_guard.schema import Mismatch, Verdict
from readback_guard.score import localized, score


def ex(i, verdict, kind="runway", expected="31", heard="13", etype="transposition"):
    errors = (Mismatch(kind, expected, heard),) if verdict == "mismatch" else ()
    meta = {"error_type": etype} if verdict == "mismatch" else {}
    return Example(i, "tower", "c", "p", Verdict(verdict, errors), meta)


def test_score_counts_recall_false_alarms_and_localization():
    examples = [ex("a", "mismatch"), ex("b", "mismatch"), ex("c", "match"), ex("d", "match")]
    preds = {
        "a": Verdict("mismatch", (Mismatch("cleared_to_land", "31", "13"),)),  # caught + localized
        "b": Verdict("unclear"),  # caught, not localized
        "c": Verdict("mismatch", (Mismatch("runway", "31", "13"),)),  # false alarm
        "d": None,  # invalid output: not flagged
    }
    s = score(examples, preds)
    assert s.recall == 1.0
    assert s.false_alarm_rate == 0.5
    assert s.precision == pytest.approx(2 / 3)
    assert s.localization == 0.5
    assert s.invalid_rate == 0.25
    assert s.unclear_rate == 0.25
    assert s.recall_by_kind == {"runway": [2, 2]}


def test_missing_prediction_is_a_miss():
    s = score([ex("a", "mismatch")], {})
    assert s.recall == 0.0 and s.invalid_rate == 1.0


def test_localization_rules():
    gold = Mismatch("flight_level", "120", "150")
    assert localized(gold, [Mismatch("altitude", "FL120", "FL150")])
    assert not localized(gold, [Mismatch("heading", "120", "150")])
    assert not localized(gold, [Mismatch("flight_level", "120", "120")])
    assert not localized(gold, [Mismatch("flight_level", "120", "1501209")])  # digit dump
    assert not localized(gold, [Mismatch("flight_level", "", "150")])  # expected missing
    freq = Mismatch("frequency", "125", "124")
    assert localized(freq, [Mismatch("frequency", "125.965", "124.965")])
    cs = Mismatch("callsign", "CSA72C", "CSA92C")
    assert localized(cs, [Mismatch("callsign", "CSA 7 2 C", "csa nine two charlie")])
    assert localized(cs, [Mismatch("callsign", "72C", "92C")])
    assert not localized(cs, [Mismatch("callsign", "CSA72C", "2C")])  # suffix hides the change
    assert not localized(cs, [Mismatch("callsign", "CSA72C", "CSA")])
