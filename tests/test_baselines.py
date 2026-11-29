import json
import json as json_mod

import httpx
import pytest

from readback_guard import baselines
from readback_guard.baselines import ChatSystem, RulesSystem, few_shot, messages
from readback_guard.build import Example
from readback_guard.schema import SYSTEM_PROMPT, Mismatch, Verdict


def ex(i, verdict="match", readback="line up runway three one csa seven two charlie"):
    errors = (Mismatch("runway", "31", "13"),) if verdict == "mismatch" else ()
    return Example(
        i,
        "train",
        "csa seven two charlie line up runway three one",
        readback,
        Verdict(verdict, errors),
    )


def test_rules_system_flags_a_wrong_runway():
    system = RulesSystem({"csa"})
    good = system.one(
        "csa seven two charlie line up runway three one",
        "line up runway three one csa seven two charlie",
    )
    bad = system.one(
        "csa seven two charlie line up runway three one",
        "line up runway one three csa seven two charlie",
    )
    assert good.verdict == "match"
    assert bad.verdict == "mismatch" and bad.errors[0].heard == "13"


def test_few_shot_is_balanced_and_reproducible():
    pool = [ex(f"m{i}") for i in range(10)] + [ex(f"x{i}", "mismatch") for i in range(10)]
    shots = few_shot(pool, 4, seed=1)
    assert [s.id for s in shots] == [s.id for s in few_shot(pool, 4, seed=1)]
    assert sum(s.label.verdict == "mismatch" for s in shots) == 2
    assert few_shot(pool, 0, seed=1) == []


def test_messages_put_shots_before_the_question():
    shot = ex("s", "mismatch")
    msgs = messages(ex("q"), [shot])
    assert msgs[0] == {"role": "system", "content": SYSTEM_PROMPT}
    assert [m["role"] for m in msgs] == ["system", "user", "assistant", "user"]
    assert json.loads(msgs[2]["content"])["verdict"] == "mismatch"


def test_single_turn_messages_match_the_training_seed_prompt():
    q = ex("q")
    msgs = messages(q, [], single_turn=True)
    assert msgs == [{"role": "user", "content": f"{SYSTEM_PROMPT}\n\nController: "
                     f"{q.instruction}\nPilot: {q.readback}"}]  # fmt: skip
    with pytest.raises(ValueError):
        messages(q, [ex("s")], single_turn=True)


def test_single_turn_chat_system_rejects_shots(chat_env, tmp_path):
    with pytest.raises(ValueError):
        ChatSystem(tmp_path, shots=[ex("s")], single_turn=True)
    assert "single-turn" in ChatSystem(tmp_path, single_turn=True).name


@pytest.fixture
def chat_env(monkeypatch):
    monkeypatch.setenv("GUARD_BASE_URL", "https://example.invalid/v1")
    monkeypatch.setenv("GUARD_API_KEY", "test-key")
    monkeypatch.setenv("GUARD_MODEL", "test-model")


def test_chat_system_parses_retries_and_caches(chat_env, monkeypatch, tmp_path):
    calls = []

    def fake_post(url, json, headers, timeout):
        calls.append(url)
        if len(calls) == 1:
            return httpx.Response(429, request=httpx.Request("POST", url))
        verdict = {
            "verdict": "mismatch",
            "errors": [{"kind": "runway", "expected": "31", "heard": "13"}],
        }
        content = f"```json\n{json_mod.dumps(verdict)}\n```"
        return httpx.Response(
            200,
            json={"choices": [{"message": {"content": content}}]},
            request=httpx.Request("POST", url),
        )

    monkeypatch.setattr(baselines.httpx, "post", fake_post)
    monkeypatch.setattr(baselines.time, "sleep", lambda s: None)
    system = ChatSystem(tmp_path, concurrency=1)
    first = system.predict([ex("a")])
    assert first["a"].verdict == "mismatch" and first["a"].errors[0].heard == "13"
    assert len(calls) == 2
    system.predict([ex("a")])  # served from the disk cache
    assert len(calls) == 2


def test_chat_system_timeout_comes_from_the_environment(chat_env, monkeypatch, tmp_path):
    timeouts = []

    def fake_post(url, json, headers, timeout):
        timeouts.append(timeout)
        content = '{"verdict": "match", "errors": [], "action": ""}'
        return httpx.Response(
            200, json={"choices": [{"message": {"content": content}}]},
            request=httpx.Request("POST", url),
        )  # fmt: skip

    monkeypatch.setattr(baselines.httpx, "post", fake_post)
    ChatSystem(tmp_path / "a", concurrency=1).predict([ex("a")])
    monkeypatch.setenv("GUARD_TIMEOUT", "900")
    ChatSystem(tmp_path / "b", concurrency=1).predict([ex("a")])
    assert timeouts == [90.0, 900.0]


def test_export_mode_collects_requests_and_imported_answers_are_served(chat_env, monkeypatch,
                                                                      tmp_path):  # fmt: skip
    def no_network(*args, **kwargs):
        raise AssertionError("export mode must not send requests")

    monkeypatch.setattr(baselines.httpx, "post", no_network)
    monkeypatch.setenv("GUARD_EXTRA_BODY", '{"chat_template_kwargs": {"enable_thinking": false}}')
    system = ChatSystem(tmp_path, concurrency=2)
    system.pending = {}
    system.predict([ex("a"), ex("b", readback="line up runway one three")])
    assert len(system.pending) == 2
    key, body = next(iter(system.pending.items()))
    assert key == baselines.cache_key("https://example.invalid/v1", body)
    assert body["chat_template_kwargs"] == {"enable_thinking": False}

    for k in system.pending:
        baselines.write_cached(tmp_path, k, '{"verdict": "match", "errors": [], "action": ""}')
    fresh = ChatSystem(tmp_path, concurrency=1)  # a normal run now needs no network at all
    out = fresh.predict([ex("a"), ex("b", readback="line up runway one three")])
    assert {v.verdict for v in out.values()} == {"match"}
