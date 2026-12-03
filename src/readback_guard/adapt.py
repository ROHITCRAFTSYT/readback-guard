"""Use Adaptive Data on exact-label rows without letting it change a label.

Every Adaptive Data run regenerates completions, and here the completion is the label. So
Adaptive Data is only asked to rewrite the `action` text (which the scorer never reads), and
`check` locks everything else. A row is kept only if Adaptive Data left the prompt byte for
byte, copied `verdict` and `errors` exactly, and wrote an `action` that fits the verdict and
states the correct values. Kept rows are re-rendered from the gold label plus the new action,
so their labels are exact by construction.

  guard-adapt sample <n> <out.jsonl>      stratified sample of seed v2 to upload
  guard-adapt check <adapted> <out-dir>   lock the adapted rows and write a drift report
  guard-adapt merge <adapted> [out-dir]   seed v3: seed v2 with every locked row's new action
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from collections import Counter, defaultdict
from collections.abc import Iterable
from pathlib import Path

from readback_guard.schema import Verdict, norm_value, parse_output
from readback_guard.score import digit_runs

ROOT = Path(__file__).resolve().parents[2]
SEED_V2 = ROOT / "data" / "seed-v2"
SEED_V3 = ROOT / "data" / "seed-v3"
UPLOAD = "adaption-seed.jsonl"
FLOOR = 20  # every stratum gets at least this many rows, so rare kinds are tested too

# Given to the completion model as a system instruction (Adaption's `blueprint` control).
BLUEPRINT = """\
Each completion is a JSON object with "verdict", "errors" and "action". The "verdict" and \
"errors" are exact labels: copy them character for character, in the same order, and never \
add, drop or change an error. Rewrite only "action": the words the controller should say next, \
in standard ICAO radiotelephony. Start with the aircraft callsign when one is known, say \
"negative" for a wrong value and give the correct value, and say "say again" when the verdict \
is "unclear". For a wrong callsign, address the aircraft the instruction was meant for. Keep it \
to one short transmission. When the verdict is "match", "action" must be an empty string. \
Return only the JSON object."""

KEPT = "kept"


def copy_kind(meta: dict) -> str:
    if meta.get("numerals"):
        return "numeral"
    return "noisy" if meta.get("noise") else "clean"


def stratum(row: dict) -> str:
    meta = row["meta"]
    kind = meta.get("error_type") or meta.get("partial") or "pair"
    return f"{meta['source']}/{kind}/{copy_kind(meta)}"


def _rank(row_id: str) -> str:
    return hashlib.sha1(row_id.encode("utf-8")).hexdigest()


def stratified_sample(rows: list[dict], n: int, floor: int = FLOOR) -> list[dict]:
    """A deterministic sample: n split across strata in proportion, topped up to `floor` each.

    The top-ups make the sample larger than n when strata are small (1,095 rows for n=1,000).
    """
    groups: dict[str, list[dict]] = defaultdict(list)
    for row in rows:
        groups[stratum(row)].append(row)
    total = len(rows)
    picked = []
    for name in sorted(groups):
        group = sorted(groups[name], key=lambda r: _rank(r["id"]))
        share = max(floor, round(n * len(group) / total))
        picked.extend(group[:share])
    return sorted(picked, key=lambda r: r["id"])


def _error_key(verdict: Verdict) -> Counter:
    return Counter((e.kind, e.expected, e.heard) for e in verdict.errors)


SIDES = {"l": "left", "r": "right", "c": "cent"}  # "cent" matches centre and center
MAX_ACTION = 200  # one short transmission


def _states(expected: str, spoken: str, runs: set[str], kind: str) -> bool:
    want = norm_value(expected)
    if not want:
        return False  # nothing to verify against, so don't take it on trust
    expected_runs = digit_runs(expected)
    if not expected_runs <= runs:  # whole numbers: "DLH4" isn't stated by "DLH45"
        return False
    if kind == "callsign" or kind == "frequency" or not expected_runs:
        # In order, not just somewhere: "121.9" isn't "heading 9 ... level 121".
        return want in spoken
    side = SIDES.get(want[-1]) if want[-1].isalpha() and want[:-1].isdigit() else None
    return side is None or want in spoken or f"{want[:-1]}{side}" in spoken


def action_states_values(gold: Verdict, action: str) -> bool:
    """The action names every correct value: whole numbers, in order where order matters,
    the callsign itself, and a runway's side ("27L" needs "27 left")."""
    spoken = norm_value(action)
    runs = digit_runs(action)
    return all(_states(err.expected, spoken, runs, err.kind) for err in gold.errors)


def lock_reason(gold: Verdict, sent_prompt: str, got_prompt: str, completion: str) -> str:
    """Why an adapted row is rejected, or KEPT. Checks run from the most to the least serious."""
    if got_prompt != sent_prompt:
        return "prompt_changed"
    got = parse_output(completion)
    if got is None:
        return "invalid_json"
    if got.verdict != gold.verdict:
        return "verdict_changed"
    if _error_key(got) != _error_key(gold):
        return "errors_changed"
    action = got.action.strip()
    if gold.verdict == "match":
        return KEPT if not action else "action_on_match"
    if not action:
        return "action_missing"
    # parse_output stringifies a non-string action; a list or object isn't a transmission.
    if len(action) > MAX_ACTION or action[0] in "[{":
        return "action_malformed"
    if not action_states_values(gold, action):
        return "action_wrong_value"
    return KEPT


def locked_row(row: dict, gold: Verdict, completion: str) -> dict:
    """The seed row with the gold label and Adaptive Data's action, rendered like the seed."""
    action = parse_output(completion).action.strip()
    label = Verdict(gold.verdict, gold.errors, action)
    return {"completion": label.render(), "id": row["id"], "prompt": row["prompt"]}


def read_rows(path: Path) -> list[dict]:
    if path.suffix == ".csv":
        with path.open(encoding="utf-8", newline="") as f:
            return list(csv.DictReader(f))
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def check(
    sent: Iterable[dict],
    adapted: Iterable[dict],
    prompt_col: str = "prompt",
    completion_col: str = "completion",
    original_prompt_col: str | None = None,
) -> tuple[list[dict], dict]:
    """Lock adapted rows against the rows that were sent. Returns kept rows and a report.

    Rows are joined on the original prompt. When the export has both an original and an
    enhanced prompt column, pass the original as `original_prompt_col` so a rewritten prompt
    is reported as `prompt_changed`. Without it, a rewritten prompt can't join and counts as
    `unmatched`. Sent rows that share a prompt (the seed has a few, always with the same
    label) are one row to Adaptive Data, whose deduplication drops the copies.
    """
    by_prompt: dict[str, dict] = {}
    sent_rows = 0
    for row in sent:
        sent_rows += 1
        twin = by_prompt.setdefault(row["prompt"], row)
        if twin["label"] != row["label"]:
            raise ValueError(f"{twin['id']} and {row['id']} share a prompt but not a label")
    reasons: Counter = Counter()
    by_stratum: dict[str, Counter] = defaultdict(Counter)
    kept, seen = [], set()
    for out in adapted:
        key = out[original_prompt_col or prompt_col]
        row = by_prompt.get(key)
        if row is None or key in seen:
            reasons["unmatched" if row is None else "duplicate"] += 1
            continue
        seen.add(key)
        gold = Verdict.from_dict(row["label"])
        reason = lock_reason(gold, row["prompt"], out[prompt_col], out[completion_col] or "")
        reasons[reason] += 1
        by_stratum[row["stratum"]][reason] += 1
        if reason == KEPT:
            kept.append(locked_row(row, gold, out[completion_col]))
    returned = sum(n for r, n in reasons.items() if r not in ("unmatched", "duplicate"))
    report = {
        "sent_rows": sent_rows,
        "sent": len(by_prompt),
        "returned": returned,
        "not_returned": len(by_prompt) - returned,
        "kept": reasons[KEPT],
        "kept_rate": round(reasons[KEPT] / returned, 4) if returned else 0.0,
        "reasons": dict(sorted(reasons.items())),
        "by_stratum": {k: dict(sorted(v.items())) for k, v in sorted(by_stratum.items())},
    }
    return sorted(kept, key=lambda r: r["id"]), report


def _same_label(gold: Verdict, completion: str) -> bool:
    got = parse_output(completion)
    return got is not None and got.verdict == gold.verdict and got.errors == gold.errors


def merge(
    seed: list[dict],
    gold: dict[str, dict],
    adapted: Iterable[dict],
    prompt_col: str = "prompt",
    completion_col: str = "completion",
    original_prompt_col: str | None = None,
) -> tuple[list[dict], dict]:
    """Seed v3: every seed row, with Adaptive Data's action wherever the lock kept it.

    `gold` maps each id to the row that was uploaded for r2. A row the lock rejected, or that
    Adaptive Data didn't return, keeps that gold completion, so no kind of row is dropped. Twins
    (seed rows that share a prompt) were one row to Adaptive Data and all get its completion.
    Every output row is checked against its gold label before it is returned.
    """
    missing = [r["id"] for r in seed if r["id"] not in gold]
    if missing:
        raise ValueError(f"no gold completion for {len(missing)} rows, e.g. {missing[0]}")
    kept, lock = check(seed, adapted, prompt_col, completion_col, original_prompt_col)
    locked = {r["prompt"]: r["completion"] for r in kept}
    rows, by_stratum = [], defaultdict(Counter)
    for row in seed:
        completion = locked.get(row["prompt"], gold[row["id"]]["completion"])
        if not _same_label(Verdict.from_dict(row["label"]), completion):
            raise ValueError(f"{row['id']}: label differs from seed v2")
        rows.append({"completion": completion, "id": row["id"], "prompt": row["prompt"]})
        by_stratum[row["stratum"]]["rows"] += 1
        by_stratum[row["stratum"]]["adapted"] += row["prompt"] in locked
    adapted_rows = sum(c["adapted"] for c in by_stratum.values())
    report = {
        "rows": len(rows),
        "adapted": adapted_rows,
        "gold": len(rows) - adapted_rows,
        "adapted_rate": round(adapted_rows / len(rows), 4) if rows else 0.0,
        "by_stratum": {k: dict(v) for k, v in sorted(by_stratum.items())},
        "lock": lock,
    }
    return rows, report


def write_jsonl(path: Path, rows: Iterable[dict]) -> None:
    """UTF-8 with LF endings on every OS, like the frozen seed files."""
    text = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
    path.write_bytes(text.encode("utf-8"))


def load_seed() -> list[dict]:
    """Seed v2 training rows joined to the exact prompt and completion that were uploaded."""
    train = read_rows(SEED_V2 / "train.jsonl")
    uploaded = {r["id"]: r for r in read_rows(SEED_V2 / UPLOAD)}
    return [
        {**row, "prompt": uploaded[row["id"]]["prompt"], "stratum": stratum(row)} for row in train
    ]


def sample_main(args: argparse.Namespace) -> None:
    picked = stratified_sample(load_seed(), args.n)
    upload = [
        {"completion": Verdict.from_dict(r["label"]).render(), "id": r["id"], "prompt": r["prompt"]}
        for r in picked
    ]
    write_jsonl(args.out, upload)
    counts = Counter(r["stratum"] for r in picked)
    for name, n in sorted(counts.items()):
        print(f"{n:5d}  {name}")
    print(f"{len(picked):5d}  rows -> {args.out}")


def check_main(args: argparse.Namespace) -> None:
    sent_ids = {r["id"] for r in read_rows(args.sent)}
    sent = [r for r in load_seed() if r["id"] in sent_ids]
    if len(sent) != len(sent_ids):
        raise SystemExit(f"{args.sent} holds ids that are not in seed v2")
    kept, report = check(
        sent,
        read_rows(args.adapted),
        args.prompt_col,
        args.completion_col,
        args.original_prompt_col,
    )
    args.out_dir.mkdir(parents=True, exist_ok=True)
    write_jsonl(args.out_dir / "locked.jsonl", kept)
    write_json(args.out_dir / "lock-report.json", report)
    print(json.dumps({k: report[k] for k in report if k != "by_stratum"}, indent=2))


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_json(path: Path, data: dict) -> None:
    path.write_bytes((json.dumps(data, indent=2) + "\n").encode("utf-8"))


def merge_main(args: argparse.Namespace) -> None:
    gold = {r["id"]: r for r in read_rows(SEED_V2 / UPLOAD)}
    rows, report = merge(
        load_seed(),
        gold,
        read_rows(args.adapted),
        args.prompt_col,
        args.completion_col,
        args.original_prompt_col,
    )
    args.out_dir.mkdir(parents=True, exist_ok=True)
    write_jsonl(args.out_dir / UPLOAD, rows)
    write_json(args.out_dir / "lock-report.json", report.pop("lock"))
    manifest = {
        "sha256": {
            UPLOAD: _sha256(args.out_dir / UPLOAD),
            "lock-report.json": _sha256(args.out_dir / "lock-report.json"),
        },
        "inputs_sha256": {
            f"seed-v2/{UPLOAD}": _sha256(SEED_V2 / UPLOAD),
            "seed-v2/train.jsonl": _sha256(SEED_V2 / "train.jsonl"),
            f"adapted/{args.adapted.name}": _sha256(args.adapted),
        },
        **report,
    }
    write_json(args.out_dir / "manifest.json", manifest)
    print(json.dumps({k: v for k, v in manifest.items() if k != "by_stratum"}, indent=2))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("sample", help="write a stratified sample of seed v2 to upload")
    s.add_argument("n", type=int)
    s.add_argument("out", type=Path)
    s.set_defaults(func=sample_main)
    c = sub.add_parser("check", help="lock adapted rows against the sample that was sent")
    c.add_argument("sent", type=Path, help="the sample file that was uploaded")
    c.add_argument("adapted", type=Path, help="Adaptive Data export (.jsonl or .csv)")
    c.add_argument("out_dir", type=Path)
    c.add_argument("--prompt-col", default="prompt")
    c.add_argument("--completion-col", default="completion")
    c.add_argument("--original-prompt-col", default=None)
    c.set_defaults(func=check_main)
    m = sub.add_parser("merge", help="build seed v3 from a full-seed Adaptive Data export")
    m.add_argument("adapted", type=Path, help="Adaptive Data export of seed v2 (.jsonl or .csv)")
    m.add_argument("out_dir", type=Path, nargs="?", default=SEED_V3)
    m.add_argument("--prompt-col", default="prompt")
    m.add_argument("--completion-col", default="completion")
    m.add_argument("--original-prompt-col", default=None)
    m.set_defaults(func=merge_main)
    args = ap.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
