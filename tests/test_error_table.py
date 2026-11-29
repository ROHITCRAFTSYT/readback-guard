import csv
import io
import json

import pytest

from readback_guard import error_table


def write_jsonl(path, rows):
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")


@pytest.fixture
def files(tmp_path):
    bench, preds = tmp_path / "bench", tmp_path / "preds"
    bench.mkdir()
    preds.mkdir()
    wrong = {
        "verdict": "mismatch",
        "action": "x",
        "errors": [{"kind": "heading", "expected": "250", "heard": "260"}],
    }
    write_jsonl(
        bench / "tower-noisy.jsonl",
        [
            {
                "id": "e1",
                "instruction": "turn left heading two five zero",
                "readback": "two six zero",
                "label": wrong,
                "meta": {"source": "planted", "error_type": "value"},
            },
            {
                "id": "e2",
                "instruction": "squawk seven",
                "readback": "squawk seven",
                "label": {"verdict": "match", "errors": [], "action": ""},
                "meta": {"source": "real"},
            },
        ],
    )
    write_jsonl(
        preds / "m-tower-noisy.jsonl",
        [
            {"id": "e1", "pred": None},
            {"id": "e2", "pred": {"verdict": "unclear", "errors": [], "action": "say again"}},
        ],
    )
    return bench, preds


@pytest.mark.parametrize(
    ("gold", "verdict", "expected"),
    [
        ("mismatch", "mismatch", "TP"),
        ("mismatch", "unclear", "TP"),
        ("mismatch", "match", "FN"),
        ("mismatch", None, "FN"),
        ("match", "mismatch", "FP"),
        ("match", "match", "TN"),
        ("match", None, "TN"),
    ],
)
def test_outcome_counts_unclear_as_flagged_and_invalid_as_not(gold, verdict, expected):
    assert error_table.outcome(gold, verdict) == expected


def test_build_rows_joins_examples_and_answers(files):
    bench, preds = files
    rows = error_table.build_rows(["tower-noisy"], {"m": "m"}, bench, preds)
    assert rows[0] == {
        "id": "e1",
        "set": "tower-noisy",
        "noisy": True,
        "controller": "turn left heading two five zero",
        "pilot": "two six zero",
        "gold_verdict": "mismatch",
        "error_kind": "heading",
        "error_type": "value",
        "expected": "250",
        "heard": "260",
        "m_verdict": "invalid",
        "m_outcome": "FN",
    }
    assert (rows[1]["error_type"], rows[1]["m_verdict"], rows[1]["m_outcome"]) == (
        "real",
        "unclear",
        "FP",
    )
    parsed = list(csv.DictReader(io.StringIO(error_table.to_csv(rows).decode("utf-8"))))
    assert [r["id"] for r in parsed] == ["e1", "e2"]
    assert b"\r" not in error_table.to_csv(rows)


def test_build_rows_refuses_atco2_before_reading_anything(tmp_path):
    for sets, models in (
        (["atco2"], {"m": "m"}),
        (["tower"], {"m": "x-atco2"}),
        (["blind"], {"m": "m"}),
    ):
        with pytest.raises(ValueError, match="must stay local"):
            error_table.build_rows(sets, models, tmp_path / "none", tmp_path / "none")
    # Not a known UWB set: refused even when the name doesn't say ATCO2.
    for sets in (["atco-2"], ["atco_2"], ["dev"], ["tower", "x"]):
        with pytest.raises(ValueError, match="not shareable"):
            error_table.build_rows(sets, {"m": "m"}, tmp_path / "none", tmp_path / "none")


def test_build_rows_fails_when_a_model_skipped_examples(files):
    bench, preds = files
    write_jsonl(preds / "m-tower-noisy.jsonl", [{"id": "e1", "pred": None}])
    with pytest.raises(ValueError, match="no answer for 1"):
        error_table.build_rows(["tower-noisy"], {"m": "m"}, bench, preds)


def test_parse_model():
    assert error_table.parse_model("r2=readback-guard-r2") == ("r2", "readback-guard-r2")
    with pytest.raises(Exception, match="name=prefix"):
        error_table.parse_model("r2")
