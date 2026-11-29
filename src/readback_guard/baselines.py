"""Systems that produce a verdict for (instruction, readback): the rule-based Readback engine
and any chat model behind an OpenAI-compatible endpoint."""

from __future__ import annotations

import hashlib
import json
import os
import random
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Protocol

import httpx
from readback import rules
from readback.compare import compare

from readback_guard.build import Example
from readback_guard.schema import (
    SYSTEM_PROMPT,
    Mismatch,
    Verdict,
    parse_output,
    seed_prompt,
    user_prompt,
)

RETRIES = 10  # free tiers throttle hard; a 429 waits for Retry-After instead of failing
RETRY_STATUS = {429, 500, 502, 503, 504}
MAX_RETRY_AFTER = 60.0


def _retry_after(resp: httpx.Response) -> float | None:
    try:
        return min(float(resp.headers.get("retry-after", "")), MAX_RETRY_AFTER)
    except ValueError:
        return None


class System(Protocol):
    name: str

    def predict(self, examples: list[Example]) -> dict[str, Verdict | None]: ...


class RulesSystem:
    """Readback's ICAO-phraseology parser + comparator (Oct 2026), unchanged."""

    name = "rules (Readback v0.1 parser + comparator)"

    def __init__(self, designators: set[str]) -> None:
        self.designators = designators

    def one(self, instruction: str, readback: str) -> Verdict:
        found = compare(
            rules.parse(instruction, self.designators), rules.parse(readback, self.designators)
        )
        errors = tuple(
            Mismatch(f.kind, f.expected, f.heard) for f in found if f.severity == "error"
        )
        return Verdict("mismatch" if errors else "match", errors)

    def predict(self, examples: list[Example]) -> dict[str, Verdict | None]:
        return {ex.id: self.one(ex.instruction, ex.readback) for ex in examples}


def few_shot(pool: list[Example], k: int, seed: int) -> list[Example]:
    """k training examples, half match and half mismatch, drawn reproducibly."""
    if k <= 0:
        return []
    rng = random.Random(seed)
    match = [e for e in pool if e.label.verdict == "match"]
    mismatch = [e for e in pool if e.label.verdict == "mismatch"]
    shots = rng.sample(mismatch, (k + 1) // 2) + rng.sample(match, k // 2)
    rng.shuffle(shots)
    return shots


def messages(example: Example, shots: list[Example], single_turn: bool = False) -> list[dict]:
    if single_turn:
        # The fine-tune is trained on the seed prompt as one user turn; evaluate it the same way.
        if shots:
            raise ValueError("single-turn prompts are zero-shot")
        return [{"role": "user", "content": seed_prompt(example.instruction, example.readback)}]
    out = [{"role": "system", "content": SYSTEM_PROMPT}]
    for s in shots:
        out.append({"role": "user", "content": user_prompt(s.instruction, s.readback)})
        out.append({"role": "assistant", "content": s.label.render()})
    out.append({"role": "user", "content": user_prompt(example.instruction, example.readback)})
    return out


def cache_key(base_url: str, body: dict) -> str:
    keyed = json.dumps({"base_url": base_url, **body}, sort_keys=True)
    return hashlib.sha256(keyed.encode()).hexdigest()


def write_cached(cache_dir: Path, key: str, content: str) -> None:
    cache_dir.mkdir(parents=True, exist_ok=True)
    path = cache_dir / f"{key}.json"
    tmp = path.with_suffix(f".{threading.get_ident()}.tmp")
    tmp.write_text(json.dumps({"content": content}), encoding="utf-8")
    os.replace(tmp, path)  # atomic: a parallel reader never sees half a file


class ChatSystem:
    """A chat model behind an OpenAI-compatible /chat/completions endpoint.

    Configured from the environment: GUARD_BASE_URL (e.g. https://api.groq.com/openai/v1),
    GUARD_API_KEY and GUARD_MODEL. GUARD_EXTRA_BODY is optional JSON merged into each request,
    e.g. {"reasoning_effort": "low"} for reasoning models; GUARD_MAX_TOKENS overrides the
    output budget and GUARD_TIMEOUT the per-request timeout in seconds (default 90; raise it for
    a slow local CPU server). Responses are cached on disk by request hash, so re-scoring never
    pays twice.
    """

    def __init__(
        self,
        cache_dir: Path,
        shots: list[Example] | None = None,
        concurrency: int = 4,
        max_tokens: int | None = None,
        single_turn: bool = False,
    ) -> None:
        if single_turn and shots:
            raise ValueError("single-turn prompts are zero-shot")
        self.single_turn = single_turn
        self.base_url = os.environ["GUARD_BASE_URL"].rstrip("/")
        self.api_key = os.environ.get("GUARD_API_KEY", "")
        self.model = os.environ["GUARD_MODEL"]
        self.shots = shots or []
        self.cache_dir = cache_dir
        self.concurrency = concurrency
        self.max_tokens = max_tokens or int(os.environ.get("GUARD_MAX_TOKENS", "400"))
        self.timeout = float(os.environ.get("GUARD_TIMEOUT", "90"))
        self.extra = json.loads(os.environ.get("GUARD_EXTRA_BODY") or "{}")
        if not isinstance(self.extra, dict):
            raise ValueError("GUARD_EXTRA_BODY must be a JSON object")
        turn = ", single-turn" if single_turn else ""
        self.name = f"{self.model} ({len(self.shots)}-shot{turn})"
        # Export mode: cache misses are collected here (key -> request body) instead of sent,
        # so another machine can answer them (see guard-run --export and guard-import).
        self.pending: dict[str, dict] | None = None
        self._lock = threading.Lock()

    def _request(self, msgs: list[dict]) -> str:
        body = {
            "model": self.model,
            "messages": msgs,
            "temperature": 0,
            "max_tokens": self.max_tokens,
            **self.extra,
        }
        key = cache_key(self.base_url, body)
        path = self.cache_dir / f"{key}.json"
        if path.exists():
            return json.loads(path.read_text(encoding="utf-8"))["content"]
        if self.pending is not None:
            with self._lock:
                self.pending[key] = body
            return ""
        headers = {"Authorization": f"Bearer {self.api_key}"}
        delay = 2.0
        for attempt in range(RETRIES + 1):
            last = attempt == RETRIES
            try:
                resp = httpx.post(
                    f"{self.base_url}/chat/completions",
                    json=body,
                    headers=headers,
                    timeout=self.timeout,
                )
            except httpx.TransportError:
                if last:
                    raise
                time.sleep(delay)
                delay = min(delay * 2, MAX_RETRY_AFTER)
                continue
            if resp.status_code in RETRY_STATUS and not last:
                # Retry-After is often a few seconds even when the per-minute budget is
                # spent, so back off exponentially as well (capped).
                time.sleep(max(_retry_after(resp) or 0.0, delay))
                delay = min(delay * 2, MAX_RETRY_AFTER)
                continue
            resp.raise_for_status()
            try:
                content = resp.json()["choices"][0]["message"].get("content") or ""
            except (KeyError, IndexError, TypeError, ValueError) as exc:
                raise RuntimeError(f"unexpected response from {self.base_url}") from exc
            if content:  # an empty reply is scored as invalid but not cached, so it's retried
                write_cached(self.cache_dir, key, content)
            return content
        raise RuntimeError("unreachable")

    def predict(self, examples: list[Example]) -> dict[str, Verdict | None]:
        def run(ex: Example) -> tuple[str, Verdict | None]:
            msgs = messages(ex, self.shots, self.single_turn)
            return ex.id, parse_output(self._request(msgs))

        with ThreadPoolExecutor(max_workers=self.concurrency) as pool:
            return dict(pool.map(run, examples))
