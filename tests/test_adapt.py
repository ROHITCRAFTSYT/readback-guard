import json

import pytest

from readback_guard import adapt
from readback_guard.schema import Mismatch, Verdict

FL = Verdict("mismatch", (Mismatch("flight_level", "120", "140"),), "Flight level mismatch.")
CS = Verdict("mismatch", (Mismatch("callsign", "CSA72C", "CSA72D"),), "Callsign mismatch.")
MATCH = Verdict("match")


def row(row_id, label, source="planted", **meta):
    return {
        "id": row_id,
        "prompt": f"rules\n\nController: {row_id}\nPilot: {row_id}",
        "label": label.to_dict(),
        "meta": {"source": source, **meta},
    }


def out(r, completion, prompt=None):
    return {"prompt": r["prompt"] if prompt is None else prompt, "completion": completion}


def adapted(label, action):
    return json.dumps({**label.to_dict(), "action": action})


def test_stratum_names_source_kind_and_copy():
    assert adapt.stratum(row("a", FL, error_type="value")) == "planted/value/clean"
    assert adapt.stratum(row("a", FL, error_type="value", noise=True)) == "planted/value/noisy"
    numeral = row("a", MATCH, "partial", partial="drop_callsign", noise=True, numerals=True)
    assert adapt.stratum(numeral) == "partial/drop_callsign/numeral"
    assert adapt.stratum(row("a", MATCH, "real")) == "real/pair/clean"


def test_sample_is_deterministic_proportional_and_keeps_rare_kinds():
    common = [row(f"v{i:03d}", FL, error_type="value") for i in range(400)]
    rare = [row(f"t{i:03d}", FL, error_type="transposition") for i in range(30)]
    rows = common + rare
    picked = adapt.stratified_sample(rows, 50, floor=10)
    kinds = [adapt.stratum(r) for r in picked]
    assert kinds.count("planted/value/clean") == round(50 * 400 / 430)
    assert kinds.count("planted/transposition/clean") == 10  # the floor, not 3
    assert picked == adapt.stratified_sample(list(reversed(rows)), 50, floor=10)


@pytest.mark.parametrize(
    ("gold", "completion", "reason"),
    [
        (FL, adapted(FL, "CSA72C, negative, climb flight level one two zero."), adapt.KEPT),
        (CS, adapted(CS, "CSA72C, that instruction was for CSA72C."), adapt.KEPT),
        (MATCH, adapted(MATCH, ""), adapt.KEPT),
        (FL, "not json", "invalid_json"),
        (FL, adapted(MATCH, ""), "verdict_changed"),
        (
            FL,
            adapted(Verdict("mismatch", (Mismatch("altitude", "120", "140"),)), "x 120"),
            "errors_changed",
        ),
        (MATCH, adapted(MATCH, "Readback correct."), "action_on_match"),
        (FL, adapted(FL, " "), "action_missing"),
        (FL, adapted(FL, "Negative, flight level one four zero."), "action_wrong_value"),
        (CS, adapted(CS, "CSA72D, confirm callsign."), "action_wrong_value"),
    ],
)
def test_lock_reason(gold, completion, reason):
    assert adapt.lock_reason(gold, "p", "p", completion) == reason


def test_lock_rejects_a_rewritten_prompt_first():
    assert adapt.lock_reason(FL, "p", "p rephrased", "not json") == "prompt_changed"


def test_check_keeps_gold_labels_with_the_new_action_and_reports_drift():
    a, b, c, d = (row(x, label) for x, label in (("a", FL), ("b", FL), ("c", MATCH), ("d", MATCH)))
    for r in (a, b, c, d):
        r["stratum"] = adapt.stratum(r)
    # Adaptive Data reorders keys and adds spaces; the kept row is re-rendered like the seed.
    a_out = json.dumps(
        {
            "action": "CSA72C, negative, flight level 120.",
            "errors": [{"heard": "140", "expected": "120", "kind": "flight_level"}],
            "verdict": "mismatch",
        },
        indent=1,
    )
    rows = [
        out(a, a_out),
        out(b, adapted(MATCH, "")),
        out(c, adapted(MATCH, "")),
        out(c, adapted(MATCH, "")),
        {"prompt": "stranger", "completion": "{}"},
    ]
    kept, report = adapt.check([a, b, c, d], rows)

    assert [r["id"] for r in kept] == ["a", "c"]
    expected = Verdict(FL.verdict, FL.errors, "CSA72C, negative, flight level 120.").render()
    assert kept[0] == {"completion": expected, "id": "a", "prompt": a["prompt"]}
    assert report["sent"] == 4 and report["returned"] == 3 and report["not_returned"] == 1
    assert report["kept"] == 2 and report["kept_rate"] == round(2 / 3, 4)
    assert report["reasons"] == {"duplicate": 1, "kept": 2, "unmatched": 1, "verdict_changed": 1}
    assert report["by_stratum"]["planted/pair/clean"] == {"kept": 2, "verdict_changed": 1}


def test_check_joins_on_the_original_prompt_when_the_export_has_both():
    a = row("a", FL)
    a["stratum"] = adapt.stratum(a)
    export = {
        "original_prompt": a["prompt"],
        "enhanced_prompt": "rewritten",
        "completion": adapted(FL, "negative 120"),
    }
    _, report = adapt.check([a], [export], "enhanced_prompt", "completion", "original_prompt")
    assert report["reasons"] == {"prompt_changed": 1}


def test_write_jsonl_uses_lf_only(tmp_path):
    path = tmp_path / "x.jsonl"
    adapt.write_jsonl(path, [{"a": 1}, {"b": "é"}])
    assert path.read_bytes() == '{"a": 1}\n{"b": "é"}\n'.encode()


RWY = Verdict("mismatch", (Mismatch("runway", "27L", "27R"),), "x")
FREQ = Verdict("mismatch", (Mismatch("frequency", "121.9", "121.7"),), "x")
DLH = Verdict("mismatch", (Mismatch("callsign", "DLH4", "DLH5"),), "x")


@pytest.mark.parametrize(
    ("gold", "action", "ok"),
    [
        (RWY, "Negative, runway two seven left.", True),
        (RWY, "Negative, runway 27L.", True),
        (RWY, "Negative, runway two seven right.", False),
        (FREQ, "Negative, contact one two one decimal niner.", True),
        (FREQ, "Negative, heading niner, flight level one two one.", False),
        (DLH, "DLH4, negative.", True),
        (DLH, "DLH45, negative.", False),
        (Verdict("mismatch", (Mismatch("runway", "", ""),), "x"), "anything", False),
    ],
)
def test_action_states_values_strictly(gold, action, ok):
    assert adapt.action_states_values(gold, action) is ok


@pytest.mark.parametrize("action", ['["negative", "120"]', "{'say': 120}", "negative 120 " * 30])
def test_lock_rejects_a_malformed_action(action):
    completion = json.dumps({**FL.to_dict(), "action": action})
    assert adapt.lock_reason(FL, "p", "p", completion) == "action_malformed"


def test_check_treats_sent_twins_as_one_row_and_refuses_conflicting_labels():
    a, b = row("a", FL), row("b", FL)
    b["prompt"] = a["prompt"]
    for r in (a, b):
        r["stratum"] = adapt.stratum(r)
    _, report = adapt.check([a, b], [out(a, adapted(FL, "negative 120"))])
    assert (report["sent_rows"], report["sent"], report["not_returned"]) == (2, 1, 0)
    b["label"] = MATCH.to_dict()
    with pytest.raises(ValueError, match="share a prompt but not a label"):
        adapt.check([a, b], [])


def test_sample_matches_the_uploaded_file():
    """`guard-adapt sample 1000` reproduces the file that was sent to Adaptive Data."""
    sent = adapt.ROOT / "data" / "adapt" / "sample-1000.jsonl"
    if not (adapt.SEED_V2 / "train.jsonl").exists() or not sent.exists():
        pytest.skip("seed v2 or the uploaded sample is not on disk")
    picked = adapt.stratified_sample(adapt.load_seed(), 1000)
    uploaded = adapt.read_rows(sent)
    assert [(r["id"], r["prompt"]) for r in picked] == [(r["id"], r["prompt"]) for r in uploaded]
    assert all(
        r["completion"] == Verdict.from_dict(p["label"]).render()
        for r, p in zip(uploaded, picked, strict=True)
    )


def test_read_rows_reads_csv(tmp_path):
    path = tmp_path / "x.csv"
    path.write_bytes(b'prompt,completion\n"a, b","{}"\n')
    assert adapt.read_rows(path) == [{"prompt": "a, b", "completion": "{}"}]


def seeded(*rows):
    for r in rows:
        r["stratum"] = adapt.stratum(r)
    gold = {r["id"]: {"completion": Verdict.from_dict(r["label"]).render()} for r in rows}
    return list(rows), gold


def test_merge_uses_the_locked_action_and_falls_back_to_gold_for_every_other_row():
    a, b, c, d = (row(x, label) for x, label in (("a", FL), ("b", FL), ("c", MATCH), ("d", FL)))
    seed, gold = seeded(a, b, c, d)
    export = [
        out(a, adapted(FL, "CSA72C, negative, flight level one two zero.")),
        out(b, adapted(MATCH, "")),  # verdict changed: b keeps its gold completion
        out(c, adapted(MATCH, "")),
    ]  # d was never returned: it keeps its gold completion too
    rows, report = adapt.merge(seed, gold, export)

    assert [r["id"] for r in rows] == ["a", "b", "c", "d"]
    assert [r["prompt"] for r in rows] == [r["prompt"] for r in seed]
    locked = Verdict(FL.verdict, FL.errors, "CSA72C, negative, flight level one two zero.")
    assert rows[0]["completion"] == locked.render()
    assert [r["completion"] for r in rows[1:]] == [gold[x]["completion"] for x in "bcd"]
    # c was kept, but a match has no action to change, so its completion is the gold one anyway.
    assert (report["rows"], report["adapted"], report["gold"]) == (4, 2, 2)
    assert report["by_stratum"]["planted/pair/clean"] == {"rows": 4, "adapted": 2}
    assert report["lock"]["reasons"] == {"kept": 2, "verdict_changed": 1}


def test_merge_gives_twins_the_same_adapted_completion():
    a, b = row("a", FL), row("b", FL)
    b["prompt"] = a["prompt"]
    seed, gold = seeded(a, b)
    rows, report = adapt.merge(seed, gold, [out(a, adapted(FL, "negative, one two zero"))])
    assert rows[0]["completion"] == rows[1]["completion"] != gold["a"]["completion"]
    assert report["adapted"] == 2


def test_merge_refuses_a_row_whose_label_would_change():
    seed, gold = seeded(row("a", FL))
    gold["a"]["completion"] = MATCH.render()  # a corrupt gold file must not pass silently
    with pytest.raises(ValueError, match="label differs"):
        adapt.merge(seed, gold, [])


def test_merge_refuses_a_gold_file_that_does_not_cover_the_seed():
    seed, gold = seeded(row("a", FL), row("b", FL))
    del gold["b"]
    with pytest.raises(ValueError, match="no gold completion"):
        adapt.merge(seed, gold, [])
