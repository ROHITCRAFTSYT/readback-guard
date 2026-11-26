"""Command-line entry points: guard-build (benchmark + seed data) and guard-run (score a system)."""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import random
import re
import sys
import tempfile
import tomllib
from datetime import UTC, datetime
from pathlib import Path

from dotenv import load_dotenv
from readback.metrics import discover_designators

from readback_guard import GENERATOR_VERSION
from readback_guard.build import NOT_AIRLINES, Example, build_examples, noisy_copy
from readback_guard.corpus import FILES, HELDOUT_PERCENT, fetch, load_uwb
from readback_guard.schema import SYSTEM_PROMPT, Mismatch, Verdict, user_prompt
from readback_guard.score import score

ROOT = Path(__file__).resolve().parents[2]
SEED = 7
BENCH_SETS = ("tower", "radar", "tower-noisy", "radar-noisy", "genuine")


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    text = "".join(json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n" for r in rows)
    path.write_text(text, encoding="utf-8", newline="\n")


def read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def readback_rev() -> str:
    data = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    return data["tool"]["uv"]["sources"]["readback"]["rev"]


def _apply_reviews(
    flagged: list[dict], split: str, decisions: dict[str, dict]
) -> tuple[list[Example], list[Example], list[dict]]:
    """Split rules-flagged real pairs into (clean matches, genuine errors, still pending)."""
    clean, genuine, pending = [], [], []
    for row in flagged:
        d = decisions.get(row["id"])
        if d is None:
            pending.append(row)
            continue
        meta = {**row["meta"], "source": "real", "reviewed": True, "review_note": d.get("note", "")}
        texts = (row["id"], split, row["instruction"], row["readback"])
        if d["decision"] == "quirk":
            clean.append(Example(*texts, Verdict("match"), meta))
        elif d["decision"] == "genuine":
            errors = tuple(Mismatch(**e) for e in d["errors"])
            label = Verdict("mismatch", errors, d.get("action", ""))
            genuine.append(Example(*texts, label, {**meta, "error_type": "genuine"}))
        # "exclude": transcript too broken to label either way
    return clean, genuine, pending


def build(raw: Path, out: Path, seed: int) -> dict:
    corpus = load_uwb(raw)
    discovered = discover_designators(t.text for t in corpus.splits["train"])
    designators = sorted(discovered - NOT_AIRLINES)
    decisions = {d["id"]: d for d in read_jsonl(ROOT / "data" / "review" / "decisions.jsonl")}
    files: dict[str, list[dict]] = {}
    counts: dict[str, dict] = {}
    genuine: list[Example] = []
    pending_all: list[dict] = []
    for split in ("train", "radar", "tower"):
        examples, flagged = build_examples(
            corpus.splits[split], split, set(designators), seed, corpus.sessions
        )
        if split == "train":
            # Flagged train pairs never enter the seed data. Reviewed genuine errors among them
            # join the genuine test set (their sessions are training sessions; see README).
            genuine += _apply_reviews(flagged, split, decisions)[1]
            noisy = [noisy_copy(e, seed) for e in examples]
            files["seed/train.jsonl"] = [e.to_dict() for e in examples + noisy]
            files["seed/adaption-seed.jsonl"] = [
                {
                    "prompt": f"{SYSTEM_PROMPT}\n\n{user_prompt(e.instruction, e.readback)}",
                    "completion": e.label.render(),
                    "id": e.id,
                }
                for e in examples + noisy
            ]
            counts[split] = {
                "examples": len(examples) + len(noisy),
                "flagged_skipped": len(flagged),
            }
            continue
        clean, real_errors, pending = _apply_reviews(flagged, split, decisions)
        examples = sorted(examples + clean, key=lambda e: e.id)
        genuine += real_errors
        pending_all += pending
        files[f"bench/{split}.jsonl"] = [e.to_dict() for e in examples]
        files[f"bench/{split}-noisy.jsonl"] = [noisy_copy(e, seed).to_dict() for e in examples]
        counts[split] = {
            "examples": len(examples),
            "mismatch": sum(e.label.verdict == "mismatch" for e in examples),
            "flagged_for_review": len(flagged),
        }
    files["bench/genuine.jsonl"] = [e.to_dict() for e in sorted(genuine, key=lambda e: e.id)]
    files["review/pending.jsonl"] = pending_all
    files["bench/designators.json"] = designators  # type: ignore[assignment]

    for rel, rows in files.items():
        target = out / rel
        if rel.endswith(".json"):
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(json.dumps(rows, indent=1) + "\n", encoding="utf-8", newline="\n")
        else:
            write_jsonl(target, rows)
    manifest = {
        "generator_version": GENERATOR_VERSION,
        "readback_rev": readback_rev(),
        "seed": seed,
        "heldout_percent": HELDOUT_PERCENT,
        "clips_dropped": corpus.dropped,
        # The corpora are fetched from a moving branch, so their exact bytes are recorded.
        "raw_sha256": {name: sha256(raw / name) for name in sorted(FILES)},
        "counts": {**counts, "genuine": len(genuine), "pending_review": len(pending_all)},
        "sha256": {rel: sha256(out / rel) for rel in sorted(files) if rel.startswith("bench/")},
        "seed_sha256": {rel: sha256(out / rel) for rel in sorted(files) if rel.startswith("seed/")},
    }
    return manifest


def installed_readback_rev() -> str | None:
    """Commit of the installed readback package, from its PEP 610 direct_url.json."""
    try:
        info = json.loads(importlib.metadata.distribution("readback").read_text("direct_url.json"))
    except (importlib.metadata.PackageNotFoundError, TypeError, json.JSONDecodeError):
        return None
    return (info.get("vcs_info") or {}).get("commit_id")


def check(raw: Path, seed: int, manifest_path: Path) -> list[str]:
    """Every reason the committed benchmark can't be trusted; empty when it checks out."""
    committed = json.loads(manifest_path.read_text(encoding="utf-8"))
    problems = []
    for key, now in (("generator_version", GENERATOR_VERSION), ("readback_rev", readback_rev())):
        if committed.get(key) != now:
            problems.append(f"{key}: manifest {committed.get(key)!r}, code {now!r}")
    if (rev := installed_readback_rev()) != readback_rev():
        problems.append(f"installed readback is {rev!r}, pinned {readback_rev()!r}: run uv sync")
    for rel, digest in {**committed["sha256"], **committed["seed_sha256"]}.items():
        path = ROOT / "data" / rel
        if not path.exists() or sha256(path) != digest:
            problems.append(f"data/{rel} on disk doesn't match the manifest")
    with tempfile.TemporaryDirectory() as tmp:
        fresh = build(raw, Path(tmp), seed)
    for key in ("raw_sha256", "sha256", "seed_sha256", "counts"):
        if fresh[key] != committed.get(key):
            problems.append(f"a fresh build gives a different {key}")
    return problems


def build_main() -> int:
    ap = argparse.ArgumentParser(description="Build the Readback-Guard benchmark and seed data.")
    ap.add_argument("--raw", type=Path, default=ROOT / "data" / "raw")
    ap.add_argument("--fetch", action="store_true", help="download the corpora first")
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument(
        "--check",
        action="store_true",
        help="verify data/ against the manifest and that a fresh build reproduces it",
    )
    ap.add_argument(
        "--freeze",
        action="store_true",
        help="write and freeze the benchmark; needed to replace an already frozen one",
    )
    args = ap.parse_args()
    if args.fetch:
        fetch(args.raw)
    manifest_path = ROOT / "data" / "bench" / "manifest.json"
    if args.check:
        problems = check(args.raw, args.seed, manifest_path)
        print("\n".join(problems) if problems else "reproduced")
        return 1 if problems else 0
    if manifest_path.exists() and not args.freeze:
        old = json.loads(manifest_path.read_text(encoding="utf-8"))
        if "frozen_at" in old:
            print(
                f"the benchmark was frozen at {old['frozen_at']}; use --check to verify it, or "
                "--freeze to replace it on purpose (bump GENERATOR_VERSION first)",
                file=sys.stderr,
            )
            return 1
    manifest = build(args.raw, ROOT / "data", args.seed)
    if args.freeze:
        if manifest["counts"]["pending_review"]:
            print("not frozen: pairs await review in data/review/pending.jsonl", file=sys.stderr)
            return 1
        manifest["frozen_at"] = datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps(manifest["counts"], indent=2))
    return 0


def load_set(name: str) -> list[Example]:
    return [Example.from_dict(r) for r in read_jsonl(ROOT / "data" / "bench" / f"{name}.jsonl")]


def _slug(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")


def render_table(results_dir: Path) -> str:
    rows = []
    for path in sorted(results_dir.glob("*.json")):
        r = json.loads(path.read_text(encoding="utf-8"))
        for name, s in r["sets"].items():
            rows.append(
                f"| {r['system']} | {name} | {s['n']} | {s['recall']:.1%} | "
                f"{s['false_alarm_rate']:.1%} | {s['precision']:.1%} | {s['f1']:.1%} | "
                f"{s['localization']:.1%} | {s['invalid_rate']:.1%} |"
            )
    return "\n".join(
        [
            "# Results",
            "",
            "Generated by `guard-run`. Recall = share of readback errors flagged; false alarms "
            "= share of correct readbacks flagged; localization = of caught errors, share where "
            "the element and the wrong value are named. Sets are described in the README.",
            "",
            "| System | Set | n | Recall | False alarms | Precision | F1 | Localization "
            "| Invalid |",
            "|---|---|---|---|---|---|---|---|---|",
            *rows,
            "",
            "13 of the 19 genuine errors were found by reviewing pairs the rules engine "
            "flagged, so its genuine recall is inflated; the other 6 came from a near-miss "
            "check that doesn't use it.",
            "",
        ]
    )


def run_main() -> int:
    ap = argparse.ArgumentParser(description="Score a system on the frozen benchmark.")
    ap.add_argument("--system", choices=["rules", "chat"], required=True)
    ap.add_argument("--sets", default=",".join(BENCH_SETS))
    ap.add_argument("--shots", type=int, default=0, help="few-shot examples (chat only)")
    ap.add_argument("--limit", type=int, default=0, help="score a random subset of each set")
    ap.add_argument("--concurrency", type=int, default=4)
    ap.add_argument("--label", default="", help="name for this system in the results table")
    args = ap.parse_args()
    load_dotenv(ROOT / ".env")

    designators = set(json.loads((ROOT / "data" / "bench" / "designators.json").read_text()))
    if args.system == "rules":
        from readback_guard.baselines import RulesSystem

        system = RulesSystem(designators)
    else:
        from readback_guard.baselines import ChatSystem, few_shot

        pool = [Example.from_dict(r) for r in read_jsonl(ROOT / "data" / "seed" / "train.jsonl")]
        pool = [e for e in pool if not e.meta.get("noise")]
        system = ChatSystem(
            ROOT / "results" / "cache",
            shots=few_shot(pool, args.shots, SEED),
            concurrency=args.concurrency,
        )
    name = args.label or system.name
    result = {
        "system": name,
        "run_at": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "limit": args.limit,
        "sets": {},
    }
    for set_name in args.sets.split(","):
        examples = load_set(set_name)
        if args.limit and len(examples) > args.limit:
            examples = random.Random(SEED).sample(examples, args.limit)
        preds = system.predict(examples)
        s = score(examples, preds)
        result["sets"][set_name] = s.to_dict()
        write_jsonl(
            ROOT / "results" / "predictions" / f"{_slug(name)}-{set_name}.jsonl",
            [
                {"id": e.id, "pred": preds[e.id].to_dict() if preds[e.id] else None}
                for e in examples
            ],
        )
        print(
            f"{set_name}: recall {s.recall:.1%}, false alarms {s.false_alarm_rate:.1%}, "
            f"F1 {s.f1:.1%}, localization {s.localization:.1%}, invalid {s.invalid_rate:.1%}"
        )
    results_dir = ROOT / "results"
    results_dir.mkdir(exist_ok=True)
    (results_dir / f"{_slug(name)}.json").write_text(
        json.dumps(result, indent=2) + "\n", encoding="utf-8", newline="\n"
    )
    (results_dir / "RESULTS.md").write_text(render_table(results_dir), encoding="utf-8")
    return 0
