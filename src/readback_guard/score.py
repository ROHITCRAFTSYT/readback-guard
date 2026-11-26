"""Score predicted verdicts against exact labels.

The primary number is recall on mismatches: a missed readback error is the dangerous failure.
"unclear" counts as flagged (the controller would ask again), so it helps recall and costs
precision. A response that holds no valid verdict counts as not flagged, and the invalid rate
is reported on its own so a model can't hide behind broken output.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass

from readback.normalize import canonical

from readback_guard.build import Example
from readback_guard.schema import Mismatch, Verdict, norm_value

ALTITUDE_FAMILY = {"flight_level", "altitude"}
RUNWAY_FAMILY = {"runway", "cleared_to_land", "cleared_for_takeoff", "line_up", "hold_short"}


def _same_kind(a: str, b: str) -> bool:
    if a == b:
        return True
    return any(a in fam and b in fam for fam in (ALTITUDE_FAMILY, RUNWAY_FAMILY))


def digit_runs(value: str) -> set[str]:
    """Whole numbers in a value: "121.975" -> {"121", "975"}, "FL120" -> {"120"}."""
    runs, cur = set(), ""
    for tok in canonical(value):
        if tok.isdigit():
            cur += tok
        else:
            if cur:
                runs.add(cur)
            cur = ""
    if cur:
        runs.add(cur)
    return runs


def _callsign_localized(gold: Mismatch, p: Mismatch) -> bool:
    heard, expected, got = norm_value(gold.heard), norm_value(gold.expected), norm_value(p.heard)
    if not got:
        return False
    if got == heard:
        return True
    # Pilots abbreviate callsigns ("CSA72C" -> "72C"). A reported suffix counts only if it
    # differs from the instructed callsign's suffix, i.e. it shows the changed character.
    return len(got) >= 2 and heard.endswith(got) and not expected.endswith(got)


def localized(gold: Mismatch, predicted: Iterable[Mismatch]) -> bool:
    """The prediction names the planted element, the value the controller said and the wrong
    value the pilot said. Values must match whole: "430" isn't found in "134430999"."""
    for p in predicted:
        if not _same_kind(gold.kind, p.kind):
            continue
        if gold.kind == "callsign":
            if _callsign_localized(gold, p):
                return True
        elif gold.heard in digit_runs(p.heard) and (
            not gold.expected or gold.expected in digit_runs(p.expected)
        ):
            return True
    return False


@dataclass(frozen=True)
class Score:
    n: int
    n_mismatch: int
    n_match: int
    recall: float
    false_alarm_rate: float
    precision: float
    f1: float
    localization: float  # of caught mismatches, share where the element and value are right
    invalid_rate: float
    unclear_rate: float
    recall_by_kind: dict
    recall_by_error_type: dict

    def to_dict(self) -> dict:
        return self.__dict__.copy()


def _ratio(a: int, b: int) -> float:
    return a / b if b else 0.0


def score(examples: list[Example], predictions: dict[str, Verdict | None]) -> Score:
    tp = fp = invalid = unclear = loc = 0
    n_mis = n_match = 0
    kind_total, kind_hit = Counter(), Counter()
    type_total, type_hit = Counter(), Counter()
    for ex in examples:
        pred = predictions.get(ex.id)
        if pred is None:
            invalid += 1
        elif pred.verdict == "unclear":
            unclear += 1
        flagged = pred is not None and pred.flagged
        if ex.label.verdict == "mismatch":
            n_mis += 1
            kind = ex.label.errors[0].kind if ex.label.errors else "unknown"
            etype = ex.meta.get("error_type", "genuine")
            kind_total[kind] += 1
            type_total[etype] += 1
            if flagged:
                tp += 1
                kind_hit[kind] += 1
                type_hit[etype] += 1
                if ex.label.errors and localized(ex.label.errors[0], pred.errors):
                    loc += 1
        else:
            n_match += 1
            if flagged:
                fp += 1
    recall = _ratio(tp, n_mis)
    precision = _ratio(tp, tp + fp)
    return Score(
        n=len(examples),
        n_mismatch=n_mis,
        n_match=n_match,
        recall=recall,
        false_alarm_rate=_ratio(fp, n_match),
        precision=precision,
        f1=_ratio(2 * precision * recall, precision + recall) if precision + recall else 0.0,
        localization=_ratio(loc, tp),
        invalid_rate=_ratio(invalid, len(examples)),
        unclear_rate=_ratio(unclear, len(examples)),
        recall_by_kind={k: [kind_hit[k], kind_total[k]] for k in sorted(kind_total)},
        recall_by_error_type={k: [type_hit[k], type_total[k]] for k in sorted(type_total)},
    )
