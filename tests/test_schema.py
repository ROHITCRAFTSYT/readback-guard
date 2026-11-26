import pytest

from readback_guard.schema import Mismatch, Verdict, norm_value, parse_output


def test_render_round_trips_through_parse_output():
    v = Verdict("mismatch", (Mismatch("squawk", "1404", "1402"),), "Negative, squawk 1404.")
    assert parse_output(v.render()) == v


@pytest.mark.parametrize(
    "text",
    [
        '```json\n{"verdict": "match", "errors": [], "action": ""}\n```',
        '<think>the pilot said 1402</think>{"verdict": "MATCH", "errors": []}',
        'Sure! Here it is: {"verdict": "match", "errors": [], "action": ""} hope this helps',
    ],
)
def test_parse_output_tolerates_wrappers(text):
    assert parse_output(text) == Verdict("match")


def test_parse_output_handles_braces_inside_strings():
    text = '{"verdict": "unclear", "errors": [], "action": "say again {squawk}"}'
    assert parse_output(text).action == "say again {squawk}"


@pytest.mark.parametrize(
    "text", ["", "no json here", '{"verdict": "maybe"}', '{"errors": []}', "{broken"]
)
def test_parse_output_rejects_invalid(text):
    assert parse_output(text) is None


def test_unclear_counts_as_flagged():
    assert Verdict("unclear").flagged
    assert not Verdict("match").flagged


def test_norm_value_unifies_spoken_and_written_forms():
    assert norm_value("one two one decimal niner") == norm_value("121.9")
    assert norm_value("CSA 1 DZ") == norm_value("csa one delta zulu")
