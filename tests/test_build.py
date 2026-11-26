import random

from readback.normalize import canonical

from readback_guard.build import (
    _label_planted,
    instruction_kind,
    normalized,
    plant,
    transpose_error,
    unanchored_error,
    value_kind,
)

DESIGNATORS = {"csa", "lufthansa"}


def test_value_kind_reads_the_neighbouring_keyword():
    toks = canonical("climb flight level three two zero")
    assert value_kind(toks, 3, 6) == "flight_level"
    toks = canonical("reduce speed one seven zero knots")
    assert value_kind(toks, 2, 5) == "speed"
    toks = canonical("contact one two five decimal nine")
    assert value_kind(toks, 5, 6) == "frequency"


def test_transposition_swaps_two_digits_of_an_echoed_value():
    ins = "csa seven two charlie line up runway three one"
    rb = "line up runway three one csa seven two charlie"
    mutated, info = transpose_error(ins, rb, random.Random(0))
    assert info == {"type": "transposition"}
    assert "runway one three" in mutated


def test_transposition_skips_values_whose_swap_appears_in_the_instruction():
    ins = "runway one three hold short runway three one"
    rb = "hold short runway three one"
    assert transpose_error(ins, rb, random.Random(0)) is None


def test_label_planted_names_value_and_callsign_errors():
    ins = "csa seven two charlie line up runway three one"
    rb = normalized("line up runway three one csa seven two charlie")
    value = _label_planted(ins, rb, "line up runway three five csa seven two charlie", DESIGNATORS)
    assert (value.kind, value.expected, value.heard) == ("runway", "31", "35")
    cs = _label_planted(ins, rb, "line up runway three one csa nine two charlie", DESIGNATORS)
    assert (cs.kind, cs.expected, cs.heard) == ("callsign", "CSA72C", "CSA92C")


def test_plant_always_produces_a_true_mismatch():
    ins = "lufthansa two hotel tango descend flight level one two zero squawk one four zero four"
    rb = "descend flight level one two zero squawk one four zero four lufthansa two hotel tango"
    seen = set()
    for seed in range(60):
        res = plant(ins, rb, DESIGNATORS, random.Random(seed))
        assert res is not None
        mutated, mismatch, how = res
        seen.add(how)
        assert canonical(mutated) != canonical(rb)
        assert mismatch.expected != mismatch.heard
        if mismatch.kind != "callsign":
            assert mismatch.expected in "".join(canonical(ins))
    assert {"value", "callsign", "transposition"} <= seen


def test_normalized_is_idempotent():
    for text in ["m sierra four", "csa one delta zulu runway three one"]:
        assert normalized(normalized(text)) == normalized(text)


def test_unanchored_error_labels_the_element_from_the_instruction():
    ins = "csa two nine six descend flight level two five zero"
    rb = "descending two five zero csa two nine six"
    mutated, mismatch = unanchored_error(ins, rb, DESIGNATORS, random.Random(2))
    assert mismatch.kind == "flight_level" and mismatch.expected == "250"
    assert mismatch.heard != "250" and "csa two nine six" in mutated


def test_unanchored_error_never_touches_callsign_or_wind():
    ins = "csa seven four three runway one three cleared to land wind two one zero degrees"
    rb = "cleared to land csa seven four three"
    assert unanchored_error(ins, rb, DESIGNATORS, random.Random(0)) is None
    assert instruction_kind(canonical("wind two one zero degrees"), list("210")) is None
    assert instruction_kind(canonical("turn left two seven zero"), list("270")) == "heading"


def test_plant_uses_unanchored_values_when_that_is_all_there_is():
    ins = "csa two nine six descend flight level two five zero"
    rb = "descending two five zero"
    kinds = {plant(ins, rb, DESIGNATORS, random.Random(s))[2] for s in range(20)}
    assert "unanchored" in kinds


def test_instruction_kind_requires_the_whole_value():
    ins = canonical("confirm qnh one zero two three")
    assert instruction_kind(ins, list("023")) is None
    assert instruction_kind(ins, list("1023")) == "qnh"


def test_instruction_kind_skips_callsigns_and_ambiguous_values():
    ins = canonical("speed bird one five seven contact bratislava one two five decimal nine")
    assert instruction_kind(ins, list("157"), {"bird"}) is None
    assert instruction_kind(ins, list("157")) is None  # "bird" stops the cue search
    sub_run = canonical("descend flight level nine zero contact radar one one nine zero")
    assert instruction_kind(sub_run, list("90")) == "flight_level"  # "1190" isn't "90"
    twice = canonical("descend flight level one two zero speed one two zero")
    assert instruction_kind(twice, list("120")) is None  # same value, two roles


def test_suspicious_catches_values_and_callsigns_the_rules_engine_misses():
    from readback_guard.build import suspicious

    ins = "csa two seven reduce speed one six zero or greater"
    assert suspicious(ins, "one seven zero csa two seven", {"csa"})[0]["type"] == "near_miss"
    assert suspicious(ins, "one six zero csa two seven", {"csa"}) == []
    # "csa zero two" for "csa eight zero two" is a legal abbreviation, not an error
    assert suspicious("csa zero two climb", "csa eight zero two", {"csa"}) == []
    wrong = suspicious("csa seven two charlie climb", "csa nine two charlie", {"csa"})
    assert wrong[0]["type"] == "callsign_disagrees"


def test_suspicious_ignores_run_together_and_own_state_numbers():
    from readback_guard.build import suspicious

    ins = "austrian three seven seven alfa contact praha one three three decimal three nine zero"
    assert suspicious(ins, "one three three three nine zero three seven seven alfa", set()) == []
    fl = "lot four one two six descend flight level two nine zero"
    assert suspicious(fl, "leaving flight level three one zero for two nine zero", set()) == []
    climb = "aeroflot one two four roger climb to flight level three five zero"
    assert suspicious(climb, "three four zero aeroflot one two four", set())[0]["expected"] == "350"
