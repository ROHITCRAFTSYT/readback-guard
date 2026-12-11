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
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path

from dotenv import load_dotenv
from readback.metrics import discover_designators

from readback_guard import GENERATOR_VERSION
from readback_guard.blind import ATCO2_FILE, ATCO2_URL, build_blind, candidates, load_atco2
from readback_guard.build import NOT_AIRLINES, Example, build_examples, noisy_copy
from readback_guard.corpus import FILES, HELDOUT_PERCENT, fetch, load_uwb
from readback_guard.schema import Mismatch, Verdict, seed_prompt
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
            files["seed/adaption-seed.jsonl"] = adaption_rows(examples + noisy)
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


SEED_V2_DIR = ROOT / "data" / "seed-v2"
SEED_V2_MANIFEST = SEED_V2_DIR / "manifest.json"


def adaption_rows(examples: list[Example]) -> list[dict]:
    return [
        {
            "prompt": seed_prompt(e.instruction, e.readback),
            "completion": e.label.render(),
            "id": e.id,
        }
        for e in examples
    ]


def build_seed_v2(raw: Path, out: Path, seed: int) -> dict:
    """Write seed v2 (train, Adaption upload, dev) under `out` and return its manifest."""
    from readback_guard.seed_v2 import DEV_PERCENT, SEED_V2_VERSION, build_v2, counts

    corpus = load_uwb(raw)
    designators = set(json.loads((ROOT / "data" / "bench" / "designators.json").read_text()))
    examples, _ = build_examples(
        corpus.splits["train"], "train", designators, seed, corpus.sessions
    )
    real = [e for e in examples if e.meta.get("source") == "real"]
    sets = build_v2(real, designators, seed)
    files = {
        "train.jsonl": [e.to_dict() for e in sets["train"]],
        "adaption-seed.jsonl": adaption_rows(sets["train"]),
        "dev.jsonl": [e.to_dict() for e in sets["dev"]],
        "dev-noisy.jsonl": [e.to_dict() for e in sets["dev-noisy"]],
    }
    for rel, rows in files.items():
        write_jsonl(out / rel, rows)
    return {
        "seed_v2_version": SEED_V2_VERSION,
        "readback_rev": readback_rev(),
        "seed": seed,
        "dev_percent": DEV_PERCENT,
        "raw_sha256": {name: sha256(raw / name) for name in sorted(FILES)},
        "counts": {name: counts(sets[name]) for name in ("train", "dev")},
        "sha256": {rel: sha256(out / rel) for rel in sorted(files)},
    }


def check_seed_v2(raw: Path, seed: int) -> list[str]:
    if not SEED_V2_MANIFEST.exists():
        return []
    committed = json.loads(SEED_V2_MANIFEST.read_text(encoding="utf-8"))
    problems = [
        f"data/seed-v2/{rel} on disk doesn't match its manifest"
        for rel, digest in committed["sha256"].items()
        if not (SEED_V2_DIR / rel).exists() or sha256(SEED_V2_DIR / rel) != digest
    ]
    with tempfile.TemporaryDirectory() as tmp:
        fresh = build_seed_v2(raw, Path(tmp), seed)
    for key in ("seed_v2_version", "raw_sha256", "sha256", "counts"):
        if fresh[key] != committed.get(key):
            problems.append(f"a fresh seed v2 build gives a different {key}")
    return problems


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
    ap.add_argument(
        "--blind",
        action="store_true",
        help="build the local ATCO2 blind set from data/blind/atco2-review.jsonl",
    )
    ap.add_argument(
        "--seed-v2",
        action="store_true",
        help="build training seed v2 (generator v4) and its dev split under data/seed-v2",
    )
    args = ap.parse_args()
    if args.fetch:
        fetch(args.raw)
    if args.seed_v2 and not args.check:
        manifest = build_seed_v2(args.raw, SEED_V2_DIR, args.seed)
        SEED_V2_MANIFEST.write_text(
            json.dumps(manifest, indent=2) + "\n", encoding="utf-8", newline="\n"
        )
        print(json.dumps(manifest["counts"], indent=2))
        return 0
    if args.blind:
        if args.fetch:
            fetch_atco2(args.raw)
        return blind_main(args.raw, args.seed, args.freeze)
    manifest_path = ROOT / "data" / "bench" / "manifest.json"
    if args.check:
        problems = (
            check(args.raw, args.seed, manifest_path)
            + check_blind(args.raw, args.seed)
            + check_seed_v2(args.raw, args.seed)
        )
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


BLIND_DIR = ROOT / "data" / "blind"  # gitignored: ATCO2's terms forbid sharing derived data
BLIND_MANIFEST = ROOT / "data" / "bench" / "atco2-blind.manifest.json"  # committed: hashes only
# Clip ids that Readback's October ATCO2 blind sets used (to grade its tagger and Glimmer
# fine-tune). Kept locally, ids only, so the overlap flag can be rebuilt.
READBACK_SEEN = BLIND_DIR / "readback-seen-ids.json"
BLIND_FILES = ("atco2-candidates.jsonl", "atco2-review.jsonl", "atco2.jsonl", "atco2-noisy.jsonl")


def blind_designators(clips: list) -> set[str]:
    uwb = set(json.loads((ROOT / "data" / "bench" / "designators.json").read_text()))
    return uwb | (discover_designators(c.text for c in clips) - NOT_AIRLINES)


def build_blind_set(raw: Path, out_dir: Path, seed: int) -> dict:
    """Build the ATCO2 blind set into out_dir from the local review decisions."""
    clips, unparsed = load_atco2(raw)
    designators = blind_designators(clips)
    cands = candidates(clips, designators)
    decisions = {d["id"]: d for d in read_jsonl(BLIND_DIR / "atco2-review.jsonl")}
    seen = set(json.loads(READBACK_SEEN.read_text())) if READBACK_SEEN.exists() else set()
    examples, pending = build_blind(cands, decisions, designators, seed, seen)
    noisy = [noisy_copy(e, seed) for e in examples]
    write_jsonl(out_dir / "atco2-candidates.jsonl", cands)
    if out_dir != BLIND_DIR:
        write_jsonl(out_dir / "atco2-review.jsonl", read_jsonl(BLIND_DIR / "atco2-review.jsonl"))
    write_jsonl(out_dir / "atco2.jsonl", [e.to_dict() for e in examples])
    write_jsonl(out_dir / "atco2-noisy.jsonl", [e.to_dict() for e in noisy])
    write_jsonl(out_dir / "atco2-pending.jsonl", pending)
    mismatch = [e for e in examples if e.label.verdict == "mismatch"]
    kinds = [d["decision"] for d in decisions.values()]
    return {
        "generator_version": GENERATOR_VERSION,
        "seed": seed,
        "atco2_raw_sha256": sha256(raw / ATCO2_FILE),
        "readback_seen_sha256": sha256(READBACK_SEEN) if READBACK_SEEN.exists() else None,
        "counts": {
            "clips_unparsed": unparsed,
            "candidates": len(cands),
            "reviewed_match": kinds.count("match"),
            "reviewed_genuine": kinds.count("genuine"),
            "reviewed_excluded": kinds.count("exclude"),
            "pending_review": len(pending),
            "examples": len(examples),
            "mismatch": len(mismatch),
            "by_error_type": dict(Counter(e.meta["error_type"] for e in mismatch)),
            "airports": len({e.meta["airport"] for e in examples}),
            "overlap_with_readback_blind": sum(e.meta["readback_blind_overlap"] for e in examples),
        },
        "sha256": {name: sha256(out_dir / name) for name in BLIND_FILES},
    }


def check_blind(raw: Path, seed: int) -> list[str]:
    """Verify the local blind set against the committed manifest (skipped without it)."""
    if not BLIND_MANIFEST.exists() or not (BLIND_DIR / "atco2-review.jsonl").exists():
        return []
    committed = json.loads(BLIND_MANIFEST.read_text(encoding="utf-8"))
    problems = [
        f"data/blind/{name} doesn't match the blind manifest"
        for name, digest in committed["sha256"].items()
        if not (BLIND_DIR / name).exists() or sha256(BLIND_DIR / name) != digest
    ]
    with tempfile.TemporaryDirectory() as tmp:
        fresh = build_blind_set(raw, Path(tmp), seed)
    for key in ("generator_version", "atco2_raw_sha256", "counts", "sha256"):
        if fresh[key] != committed.get(key):
            problems.append(f"a fresh blind build gives a different {key}")
    return problems


def fetch_atco2(raw: Path) -> None:
    """Download the ATCO2 1-hour test set (ATCO2 end-user terms apply; never commit it)."""
    import httpx

    target = raw / ATCO2_FILE
    if target.exists():
        return
    raw.mkdir(parents=True, exist_ok=True)
    tmp = target.with_suffix(".part")
    with httpx.stream("GET", ATCO2_URL, follow_redirects=True, timeout=120) as resp:
        resp.raise_for_status()
        with tmp.open("wb") as fh:
            for chunk in resp.iter_bytes():
                fh.write(chunk)
    tmp.replace(target)


def blind_main(raw: Path, seed: int, freeze: bool) -> int:
    if BLIND_MANIFEST.exists() and not freeze:
        old = json.loads(BLIND_MANIFEST.read_text(encoding="utf-8"))
        if "frozen_at" in old:
            print(f"the blind set was frozen at {old['frozen_at']}; use --freeze to replace it",
                  file=sys.stderr)  # fmt: skip
            return 1
    manifest = build_blind_set(raw, BLIND_DIR, seed)
    if freeze:
        if manifest["counts"]["pending_review"]:
            print("not frozen: candidates await review in data/blind/atco2-pending.jsonl",
                  file=sys.stderr)  # fmt: skip
            return 1
        manifest["frozen_at"] = datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
    BLIND_MANIFEST.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps(manifest["counts"], indent=2))
    return 0


def load_set(name: str) -> list[Example]:
    if name.startswith("atco2"):
        folder = BLIND_DIR
    elif name.startswith("dev"):
        folder = SEED_V2_DIR
    elif name.startswith("clearance"):
        folder = ROOT / "data" / "bench-r4"  # R4's clearance-error set; the v1 bench is frozen
    else:
        folder = ROOT / "data" / "bench"
    path = folder / f"{name}.jsonl"
    if not path.exists():
        raise FileNotFoundError(f"{path} not found" + (" (ATCO2 sets are local only)" if
                                folder == BLIND_DIR else ""))  # fmt: skip
    return [Example.from_dict(r) for r in read_jsonl(path)]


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


def chat_system(shots: int, concurrency: int, single_turn: bool = False):
    from readback_guard.baselines import ChatSystem, few_shot

    pool = [Example.from_dict(r) for r in read_jsonl(ROOT / "data" / "seed" / "train.jsonl")]
    pool = [e for e in pool if not e.meta.get("noise")]
    return ChatSystem(
        ROOT / "results" / "cache",
        shots=few_shot(pool, shots, SEED),
        concurrency=concurrency,
        single_turn=single_turn,
    )


def sampled(set_name: str, limit: int) -> list[Example]:
    examples = load_set(set_name)
    if limit and len(examples) > limit:
        examples = random.Random(SEED).sample(examples, limit)
    return examples


def export_requests(args: argparse.Namespace) -> int:
    """Collect the requests guard-run would send, for a machine with a GPU to answer.

    Same sets, sampling, shots and env (GUARD_BASE_URL is only a cache label here), so after
    guard-import the normal guard-run finds every answer in the cache."""
    if args.system != "chat":
        raise SystemExit("--export only applies to --system chat")
    sets = args.sets.split(",")
    local = [s for s in sets if s.startswith("atco2")]
    if local:  # ATCO2's terms don't allow sharing derived text, so it never leaves this machine
        print(f"skipping {', '.join(local)}: ATCO2-derived text stays local")
        sets = [s for s in sets if not s.startswith("atco2")]
    system = chat_system(args.shots, args.concurrency, args.single_turn)
    system.pending = {}
    for set_name in sets:
        system.predict(sampled(set_name, args.limit))
    rows = [{"key": k, "body": b} for k, b in sorted(system.pending.items())]
    write_jsonl(args.export, rows)
    print(f"{len(rows)} uncached requests -> {args.export}")
    return 0


def import_main() -> int:
    ap = argparse.ArgumentParser(description="Load answers to exported requests into the cache.")
    ap.add_argument("responses", type=Path, help='JSONL of {"key": ..., "content": ...}')
    args = ap.parse_args()
    from readback_guard.baselines import write_cached

    rows = read_jsonl(args.responses)
    for r in rows:
        if not re.fullmatch(r"[0-9a-f]{64}", r["key"]):
            raise SystemExit(f"bad cache key: {r['key']!r}")
        # Empty replies are cached too, so the scoring run stays offline (they score invalid).
        write_cached(ROOT / "results" / "cache", r["key"], r["content"] or "")
    print(f"imported {len(rows)} responses")
    return 0


def run_main() -> int:
    ap = argparse.ArgumentParser(description="Score a system on the frozen benchmark.")
    ap.add_argument("--system", choices=["rules", "chat"], required=True)
    local = ("atco2", "atco2-noisy") if (BLIND_DIR / "atco2.jsonl").exists() else ()
    ap.add_argument("--sets", default=",".join(BENCH_SETS + local))
    ap.add_argument("--shots", type=int, default=0, help="few-shot examples (chat only)")
    ap.add_argument("--limit", type=int, default=0, help="score a random subset of each set")
    ap.add_argument("--concurrency", type=int, default=4)
    ap.add_argument("--label", default="", help="name for this system in the results table")
    ap.add_argument(
        "--single-turn",
        action="store_true",
        help="chat only, zero-shot: send the seed's training prompt as one user message",
    )
    ap.add_argument(
        "--export",
        type=Path,
        help="chat only: write the uncached requests to this JSONL instead of sending them",
    )
    args = ap.parse_args()
    load_dotenv(ROOT / ".env")
    if args.export:
        return export_requests(args)

    designators = set(json.loads((ROOT / "data" / "bench" / "designators.json").read_text()))
    if args.system == "rules":
        from readback_guard.baselines import RulesSystem

        system = RulesSystem(designators)
    else:
        system = chat_system(args.shots, args.concurrency, args.single_turn)
    name = args.label or system.name
    result = {
        "system": name,
        "run_at": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "limit": args.limit,
        "sets": {},
    }
    for set_name in args.sets.split(","):
        examples = sampled(set_name, args.limit)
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
