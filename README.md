# Readback-Guard

A small open model that checks a pilot's readback against the controller's instruction and
flags any safety-critical mismatch: wrong flight level, heading, runway, squawk, frequency,
QNH, speed or callsign. It's built for the Adaption **Adaptive Intelligence Challenge**
(Nov–Dec 2026).

This repository holds the **frozen benchmark**, the **training seed data** for Adaption's
Adaptive Data and AutoScientist, the **scorer**, and the **baselines**. The model itself is
trained on Adaption and released on Hugging Face and Kaggle (links will be added here).

## The task

Input: one controller transmission and the pilot's readback, as text that may contain
transcription-style variation. Output: strict JSON.

```json
{"verdict": "mismatch",
 "errors": [{"kind": "runway", "expected": "31", "heard": "13"}],
 "action": "Negative, runway 31."}
```

`verdict` is `match`, `mismatch`, or `unclear` (a value can't be checked; the scorer counts it
as flagged, the way a controller would say "say again"). The prompt is in
[`schema.py`](src/readback_guard/schema.py).

## Benchmark (frozen 2026-11-26, generator v3)

All examples are **real controller/pilot exchanges** from UWB-ATCC, Czech radar and tower
radio transcribed by humans. Readback errors are planted, so every label is exact:

| Error type | What changes in the readback | Why it matters |
|---|---|---|
| `value` | one digit of a value next to its keyword ("runway three **five**") | the common slip |
| `unanchored` | one digit of an echoed value with **no keyword** ("cleared takeoff **five** one", "descending two **zero** five"); the element is read from the controller's wording | pilots shorten readbacks like this all the time; keyword grammars can't see it |
| `transposition` | two adjacent digits swapped (31 → 13) | the classic real readback error |
| `callsign` | one character of the pilot's callsign | wrong aircraft takes the clearance |

| Set | Examples | Mismatch | Sessions | Traffic |
|---|---|---|---|---|
| `tower` | 762 | 337 | 355 | the published UWB-ATCC test split (all tower) |
| `radar` | 675 | 287 | 246 | 20% of train sessions held out by hash (approach / area control) |
| `tower-noisy`, `radar-noisy` | same | same | same | the same examples with transcription-style variation |
| `genuine` | 19 | 19 | 19 | **real** readback errors in the corpus, found by hand review |
| `atco2` (+ `atco2-noisy`) | 149 | 70 | 7 airports | **blind, second corpus**: ATCO2, hand-paired and reviewed; local only (see below) |

- **No leakage.** Splits are by recording session. The published UWB test split shares session
  `TWR-34720N` with train, so it's dropped (moonshine-ai's session-disjoint list).
  `tests/test_bench.py` checks that no benchmark session or text appears in the training seed.
- **Same rendering for both classes.** Every transcript goes through the same
  canonical → spoken normalisation, so the text format never reveals which readbacks were
  edited.
- **Corpus readbacks aren't assumed correct.** An untouched pair becomes `match` only if
  two independent checks find nothing: the rules engine, and a near-miss check (a readback
  number one digit or one swap away from an instruction number, e.g. "three seven zero" for
  FL320). The 41 flagged pairs in the test splits were reviewed by hand; decisions are in
  [`data/review/decisions.jsonl`](data/review/decisions.jsonl). Genuine error → `genuine`,
  false alarm → kept as `match`, cut-off clip or stumble → excluded. Readback numbers that
  are neither echoed nor near misses (callsign digits after an unrecognised airline name,
  "leaving" levels) stay `match`.
- **Labels audited.** A script checks every planted label: the expected value is in the
  instruction, the heard value is in the readback, the heard value is not in the
  instruction, and no expected value is empty. Station names ("contact bratislava one two
  five…") and ordinary words that the designator discovery picks up are excluded from
  callsigns.
- **Noise preserves labels.** Noisy copies add ICAO pronunciations (niner, tree, fife),
  numerals ("121.9"), "point" for "decimal", fillers, stutters, dropped pleasantries and verb
  slips ("the send" for "descend"). A property test checks over 40 seeds that the digits,
  letters and value keywords never change. Real misrecognitions that change a digit would
  change the label, so they're not generated.
- **Frozen.** [`data/bench/manifest.json`](data/bench/manifest.json) records SHA-256 hashes,
  the generator version, the seed and the pinned Readback commit.
  `guard-build --check` rebuilds everything from the raw corpus and verifies it byte for byte.

## ATCO2 blind set (frozen 2026-11-26)

A second corpus tests whether a model generalises beyond the Prague recordings it was
trained around: ATCO2's 1-hour test set, 868 transmissions from 7 airports (Prague, Brno,
Bratislava, Zurich, Bern, Sion, Sydney), transcribed by a different team.

- **Pairing.** ATCO2 has no speaker roles, and most exchanges are split across files. Clip
  ids hold the recording, a speaker channel and offsets, so each conversation is rebuilt
  and consecutive transmissions on different channels become candidates (129).
- **Hand review.** Every candidate was checked: 79 correct readbacks, 1 genuine error (a
  callsign read back as ...952 for ...951), and 49 excluded (pilot spoke first, controller
  replies, reports, cut-off or ambiguous fragments). Correct readbacks then get planted errors
  exactly like the UWB sets: 149 examples, 70 mismatches.
- **Local only.** ATCO2's terms don't allow sharing derived data. The candidates, decisions
  and built set stay in `data/blind/` (gitignored). Only
  [`data/bench/atco2-blind.manifest.json`](data/bench/atco2-blind.manifest.json), with counts and
  SHA-256 hashes of every local file and of the source parquet, is committed. That proves the
  set was frozen before any model trained on Adaption.
- **Overlap.** 141 of 149 examples use clips that Readback's October blind sets also used to
  grade its tagger and Glimmer fine-tune (never the rules engine). That only matters when
  scoring those older models; the flag is kept per example.
- **Rebuild locally:** `uv run guard-build --fetch --blind` (needs the review file).

## Results so far

| System | tower | radar | tower-noisy | radar-noisy |
|---|---|---|---|---|
| Rules engine (Readback, Oct 2026): recall | 85.8% | 74.9% | 85.8% | 70.7% |
| Rules engine: false alarms | 0.2% | 0.5% | 0.2% | 0.3% |

On `genuine` the rules engine catches 13 of 19 real errors (68.4%). On the ATCO2 blind set (7 airports, other transcribers) recall is 78.6% and false alarms rise to 3.8%, against 0.2–0.5% on UWB. It catches **none** of
the 83 `unanchored` errors and loses flight-level recall under noise. That's the headroom a trained model has to win. Full table, including
F1, localisation and per-set details: [`results/RESULTS.md`](results/RESULTS.md).

### Off-the-shelf LLMs (4-shot, Groq, same random n≤100 per set)

| System | tower | radar | tower-noisy | radar-noisy | genuine | atco2 |
|---|---|---|---|---|---|---|
| Rules engine: recall / false alarms | 90.7 / 0.0 | 83.8 / 0.0 | 90.7 / 0.0 | 81.1 / 0.0 | 68.4 / 0.0 | 80.0 / 4.0 |
| gpt-oss-20b: recall / false alarms | 90.7 / 28.1 | 97.3 / 47.6 | 83.7 / 42.1 | 94.6 / 57.1 | 94.7 / 0.0 | 84.0 / 18.0 |
| qwen3.8-27b: recall / false alarms | 100 / 29.8 | 100 / 42.9 | — | — | — | — |

The general models catch more errors than the rules engine, including the unanchored ones it
misses entirely. But they flag 18–57% of *correct* readbacks, which is unusable on a frequency.
Most false alarms come from the habits of real readbacks: a clipped or omitted callsign
("air fra"), a frequency read back in part ("zero two seven five" for 120.275), or a run of
digits the model splits wrongly ("one two eight zero hotel" read as flight level 1280).
Learning which deviations matter is what fine-tuning has to teach. The base model has to clear
these numbers *and* bring false alarms near the rules engine's.

These rows show what a general-purpose model does; they're context, not the comparison
that counts. Groq's free tier (200,000 tokens per day per model) cut them short, and
they stop here. The comparison that counts is the ~4B base model the Adaption run fine-tunes
(picked from `training_models.list()`), zero-shot and 4-shot on every set, before and after
training.

### Base model before fine-tuning: Qwen3.5-4B (full sets, Kaggle T4)

| Qwen3.5-4B base: recall / false alarms | tower | radar | tower-noisy | radar-noisy | genuine |
|---|---|---|---|---|---|
| zero-shot | 99.1 / 36.0 | 95.8 / 36.9 | 93.2 / 63.1 | 92.3 / 62.1 | 94.7 / 0.0 |
| 4-shot | 97.9 / 48.7 | 98.3 / 42.3 | 97.0 / 69.6 | 97.2 / 66.5 | 100 / 0.0 |

This is the model the Adaption run fine-tunes, scored on every example (not a sample) with
thinking off and greedy decoding. Its output is almost always valid JSON (invalid ≤0.3%), and it
catches nearly every error. But it flags 36–49% of correct clean readbacks and 62–70% of
noisy ones. Few-shot examples make it flag more, not less. So prompting alone won't fix false
alarms. That's the target for fine-tuning: keep recall above 90% and bring false alarms down
toward the rules engine's 0–4%. Answers came from the transformers path (fp16) because vLLM
didn't start on the T4. ATCO2 can't leave this machine, so it's scored locally (see below).

### After fine-tuning: Readback-Guard r1 (Qwen3.5-4B + AutoScientist LoRA)

Trained on Adaption from the raw seed (5,198 rows, exact labels, no Adaptive Data rewriting and no
synthetic rows): AutoScientist, 3 iterations, best LoRA r32/α64, 3 epochs, lr 5e-5. Both rows below
use the same zero-shot single-turn prompt the model was trained on, on every example.

| recall / false alarms (%) | tower | radar | tower-noisy | radar-noisy | genuine |
|---|---|---|---|---|---|
| Rules engine | 85.8 / 0.2 | 74.9 / 0.5 | 85.8 / 0.2 | 70.7 / 0.3 | 68.4 / 0 |
| Qwen3.5-4B base | 95.3 / 26.8 | 92.7 / 27.8 | 86.9 / 52.2 | 87.5 / 50.3 | 94.7 / 0 |
| **Readback-Guard r1** | **99.4 / 5.2** | **95.8 / 6.4** | **94.7 / 4.9** | **86.1 / 6.7** | **100 / 0** |

Fine-tuning cuts false alarms five- to tenfold (from 27–52% to 5–7%) while keeping or raising
recall. It catches 142 of 166 `unanchored` errors (86%), which the rules engine misses entirely,
and all 19 real errors in `genuine`. Localisation (naming the right element and values) rises
from 53–68% to 92–97%. Invalid output is 0%. Two gaps remain: false alarms are still well above
the rules engine's 0.2–0.5%, and on `radar-noisy` recall is no better than the base model
(transpositions 30/42, frequencies 11/22). AutoScientist's own win rate against the base model
was 0.658; this benchmark is the measure that matters. ATCO2 results are below, with r2's.

### Readback-Guard r2 (seed v2)

Trained on Adaption from the raw seed v2 (15,855 rows; see below): AutoScientist, 3 iterations,
best LoRA r64/α128, 2 epochs, lr 1e-4 (win rate 0.671). Same single-turn prompt as above.

| recall / false alarms (%) | tower | radar | tower-noisy | radar-noisy | genuine | dev | dev-noisy |
|---|---|---|---|---|---|---|---|
| Readback-Guard r1 | 99.4 / 5.2 | 95.8 / 6.4 | 94.7 / 4.9 | 86.1 / 6.7 | 100 / 0 | 93.6 / 6.5 | 85.4 / 4.2 |
| **Readback-Guard r2** | **99.7 / 1.4** | **99.0 / 1.8** | **98.2 / 1.6** | **97.2 / 2.3** | **100 / 0** | **97.8 / 0.8** | **97.4 / 1.9** |

r2 cuts false alarms by about two thirds again (to 1.4–2.3%) and raises recall on every set,
most on `radar-noisy` (86.1% → 97.2%). By error type, across the four benchmark sets: value
444/448, callsign 452/452, transposition 180/182, unanchored 154/166 (93%, up from 86%).
Localisation is 97–98%, and invalid output is 0%. Several of the remaining false alarms come
from clipped reference transcripts ("runway one tango" against "runway one three").

### ATCO2 blind set (r2, r1 and base, scored locally)

ATCO2's text can't leave this machine, so these answers come from llama.cpp on CPU instead of
Kaggle. Each LoRA was merged into the base model and converted to Q8_0 GGUF, and the same
single-turn prompt was used, with thinking off and greedy decoding. On 9 benchmark requests, the Q8 CPU
answers were identical to the Kaggle fp16 answers.

| recall / false alarms (%) | atco2 | atco2-noisy |
|---|---|---|
| Rules engine | 78.6 / 3.8 | 77.1 / 3.8 |
| Qwen3.5-4B base | 92.9 / 19.0 | 87.1 / 43.0 |
| Readback-Guard r1 | 97.1 / 7.6 | 94.3 / 6.3 |
| **Readback-Guard r2** | **95.7 / 1.3** | **94.3 / 1.3** |

On a corpus and transcribers it never saw, r2 raises one false alarm in 79 correct readbacks
on each set (r1 raises 6 and 5, the base model 15 and 34). Its F1 is 97.1% and 96.4% (r1: 94.4%,
93.6%), and localisation is 97–98.5% (r1: 87–94%). On the clean set r2 misses one more error than
r1 (67/70 against 68/70: a callsign). On the noisy set both catch 66/70. r2 is the
first model here whose false alarms on ATCO2 are below the rules engine's 3.8%.

46 of the 149 pairs are from Prague, like UWB-ATCC. On the 103 pairs from the other 6 airports, r2
catches 46 of 48 errors (45 with noise) and flags 1 of 55 correct readbacks; r1 catches 47 and
flags 4, and the rules engine catches 34 and flags 1.

## Reproduce

```bash
uv sync
uv run guard-build --fetch --check   # download UWB-ATCC (~710 MB), rebuild, verify hashes
uv run guard-run --system rules      # score the rules baseline
# any OpenAI-compatible endpoint, e.g. the base model before fine-tuning:
GUARD_BASE_URL=... GUARD_API_KEY=... GUARD_MODEL=... uv run guard-run --system chat --shots 4
uv run pytest -q
```

Models with no hosted endpoint (the Qwen3.5-4B base model, and the fine-tune) are answered on a
Kaggle GPU. `guard-run --export` writes the exact requests it would send, without sending them.
[`kaggle/answer_requests.py`](kaggle/answer_requests.py) answers them with vLLM, or transformers
if vLLM won't run, and `guard-import` puts the answers in the cache. The normal `guard-run`
then scores them offline. ATCO2 requests are never exported.

```bash
export GUARD_BASE_URL=kaggle-vllm GUARD_MODEL=Qwen/Qwen3.5-4B \
  GUARD_EXTRA_BODY='{"chat_template_kwargs": {"enable_thinking": false}}'
uv run guard-run --system chat --shots 4 --export requests.jsonl
# attach requests.jsonl to kaggle/answer_requests.py as a dataset, run it on a GPU, then:
uv run guard-import responses.jsonl
uv run guard-run --system chat --shots 4 --sets tower,radar,tower-noisy,radar-noisy,genuine
```

For the fine-tune, set `GUARD_MODEL=adapter:<name>`, attach the LoRA files as a second Kaggle
dataset whose path contains `<name>`, and add `--single-turn` so the model sees its prompt
exactly as it was trained (the seed's single user message, zero-shot).

ATCO2 goes to a local server instead: merge the LoRA into the base model, convert it to GGUF, and serve it
with llama.cpp's `llama-server` on `127.0.0.1`. Then run `guard-run --system chat --single-turn
--sets atco2,atco2-noisy` with `GUARD_BASE_URL` pointing at that server. Raise `GUARD_TIMEOUT`
(seconds) for a slow CPU.

## Release

[`release/MODEL_CARD.md`](release/MODEL_CARD.md) is the model card for r2. `guard-release
<adapter-dir> <out-dir>` stages the AutoScientist download for Hugging Face and Kaggle. It
points the adapter at the public `Qwen/Qwen3.5-4B` base and adds the card, the exact prompt
(`prompt.txt`, LF line endings), a sha256 manifest and the Kaggle metadata. It doesn't upload anything.

## Training seed for Adaption

`data/seed/adaption-seed.jsonl`: 5,198 prompt/completion rows (2,599 examples plus a noisy
copy of each) from the 928 training sessions only. Pairs either check flags are left out. It's the starting point for Adaptive Data
(Forge, Blueprint, Expand) and AutoScientist. `data/seed/train.jsonl` holds the same examples
with labels and metadata.

### Seed v2 (generator v4, for r2)

`guard-build --seed-v2` writes `data/seed-v2/`. It uses the same real training pairs as v1, so the
v1 seed and the benchmark stay byte-identical. It aims at the two things r1 got wrong: false
alarms on correct readbacks that leave something out, and misses when digits are written as
numerals.

- **More planted errors per pair.** Anchored planting runs twice, so a second element or the callsign can
  be hit. Unanchored and transposition planting also run. Each label is exact.
- **Correct readbacks that leave something out (match).** The callsign dropped, the airline name dropped,
  one whole element dropped, or a frequency read back in part ("one two zero decimal two seven
  five" read back as "two seven five"). Every number left must be a piece of an instruction
  number, and the near-miss check must find nothing.
- **A numeral copy of every example**, next to the usual noisy copy.
- **A `dev` split**: 10% of training sessions by hash (98 sessions), for error analysis, so the
  benchmark never has to be used for that.

| | rows | match / mismatch | sessions |
|---|---:|---:|---:|
| train (clean + 2 noisy copies) | 15,855 | 7,968 / 7,887 | 830 |
| dev (clean; `dev-noisy` alongside) | 530 | 263 / 267 | 98 |

`manifest.json` records the counts by type and the file hashes. `guard-build --check`
rebuilds seed v2 along with everything else.

## Adaptive Data on exact labels

r1 and r2 were trained on the raw seed, without Adaptive Data. Every Adaptive Data run regenerates
the completions, and here the completion *is* the label. To measure what that would have done, we
ran Adaptive Data on a sample and checked every row it returned against the gold labels.

**Setup.**
- **Sample:** `guard-adapt sample 1000 data/adapt/sample-1000.jsonl`, a stratified sample of seed v2 with
  every kind and copy at least 20 rows. That's 1,095 rows; Adaptive Data's deduplication dropped 2.
- **Recipes:** deduplication on; prompt rephrasing and reasoning traces off.
- **Blueprint** (`adapt.BLUEPRINT`): copy `verdict` and `errors` exactly, and rewrite only `action`,
  which the scorer doesn't read, as the controller's ICAO reply.
- **Cost:** 11 credits.

**The check.** `guard-adapt check` keeps a returned row only if all of these hold:
- the prompt is unchanged;
- `verdict` and `errors` equal the gold label exactly;
- `action` is empty for a match, and otherwise states the correct values (whole numbers, a frequency in
  order, the callsign, a runway's side).

Kept rows are re-rendered from the gold label plus the new action, so their labels are exact by construction.

**Result.** Adaption's own evaluation rates completion quality up 16% (7.49 → 8.69; overall grade
B → B). But 388 of the 1,093 rows (35.5%) came back with a different label:

| rows | returned | kept | verdict changed | errors changed |
|---|---:|---:|---:|---:|
| correct readbacks, real pairs | 258 | 164 (64%) | 94 | – |
| correct readbacks that leave something out | 316 | 191 (60%) | 125 | – |
| … of which a frequency read back in part | 59 | 5 (8%) | 54 | – |
| planted errors | 519 | 350 (67%) | 1 | 165 |
| **all** | **1,093** | **705 (64.5%)** | **220** | **165** |

- **Correct readbacks:** 219 of 574 (38%) were relabelled `mismatch` (184) or `unclear` (35). That's the
  false-alarm failure r2 was trained out of, returned by a rewrite that looks like an improvement.
- **Errors:** 23 of the 165 changed errors were only rewritten ("CSA956" as "CSA 956"). The rest
  changed a value, such as "FRANCE1083" as "AFR1083", or "575" as "127.575". The check rejects
  every one, because the scorer compares exact values.
- **Format:** 265 completions came back inside a Markdown code fence.
- **3 rows** kept the label but named a wrong value in the new `action`.

The 705 kept rows (`data/adapt/locked.jsonl`) have exact labels and a controller-style reply. For example,
"Negative, runway 31." became "CSA731, negative, runway 31". r2 wasn't trained on them: `action` isn't
scored. r3 then tested them on the full seed (below).

**Conclusion.** On exact-label data, Adaptive Data has to be gated by a deterministic check.
Without one, about a third of the rows would have taught the model the wrong answer. The full
breakdown by kind and copy is in [`data/adapt/lock-report.json`](data/adapt/lock-report.json), and
Adaption's grade and the drift counts are in [`data/adapt/adaption-evaluation.json`](data/adapt/adaption-evaluation.json).

Reproduce: `guard-adapt sample 1000 <file>`, upload the file to Adaption and run it with the
settings above, download the result as JSONL, then run
`guard-adapt check <file> <download> <out-dir> --completion-col enhanced_completion`.

To train on Adaptive Data output, run the whole seed through it and then
`guard-adapt merge <download> --completion-col enhanced_completion`. It writes `data/seed-v3/`:
every seed v2 row, with Adaptive Data's completion where the lock kept it and the gold
completion everywhere else, so no kind of row is dropped. Prompts and labels stay identical to
seed v2, and the manifest records the sha256s and how many rows of each kind were adapted.

**r3: the full seed, label-locked. It lost to r2.** All 15,855 rows went through Adaptive Data
(Adaption's score 8.0 → 8.6). It changed 35.2% of the labels, about the same as on the sample. The
lock kept 10,132 of the 15,665 rows returned, so r3's labels are identical to r2's; the only
difference is a longer, ICAO-style `action` in 5,239 error rows (47 characters on average, against
34). AutoScientist with the same settings reached a win rate of 0.673 (r2: 0.671), with LoRA
r32/α64 and 4 epochs.

| r2 → r3 | tower | radar | tower-noisy | radar-noisy | genuine | ATCO2 |
|---|---|---|---|---|---|---|
| recall (%) | 99.7 → 98.5 | 99.0 → 95.8 | 98.2 → 93.2 | 97.2 → 88.9 | 100 → 89.5 | 95.7 → 94.3 |
| false alarms (%) | 1.4 → 4.2 | 1.8 → 7.2 | 1.6 → 4.2 | 2.3 → 7.5 | – | 1.3 → 5.1 |

Recall fell for every error type and unanchored errors dropped from 154 to 140 of 166; JSON stayed
100% valid. A higher win rate didn't mean a better checker, so r2 stays. The longer replies and
AutoScientist's different configuration both changed, and one run can't separate the two. Results:
[`results/RESULTS.md`](results/RESULTS.md); the seed: `data/seed-v3/`.

## Visualize: what the data and the errors show

We used Adaption's Visualize on two datasets, after r2 was trained. It confirmed what changed
from base to r2 and found what's left; it didn't drive the r1 → r2 change, which came from
scoring r1. Both datasets are UWB-ATCC only, with nothing from ATCO2.

- **Error table.** `guard-errors data/adapt/error-table.csv` writes one row per benchmark example in the
  UWB sets and `genuine`: the pair, the gold label and its error type, and each model's verdict and
  outcome (TP/FN/FP/TN) for the rules engine, the base model, r1 and r2. It accepts only those sets,
  so nothing ATCO2-derived can be exported. It's regenerated from the local predictions, not
  committed. It was uploaded as `readback-guard-error-table` (2,893 rows).
- **Seed v2** (`readback-guard-seed-v2-raw`), as uploaded for AutoScientist.

Every count Visualize reported was checked against our scorer and matched.

**False alarms are a noise problem, and r2 removes 95% of them.** Across the 1,626 correct
readbacks the base model raises 639 false alarms (39.3%); on the noisy copies it flags half of all
correct readbacks. r2 raises 29 (1.8%), against 94 for r1 and 5 for the rules engine. Visualize read
the 29 that are left: 16 share less than half their words with the instruction, nine readbacks are
under 60% of its length, and seven examples fail in both their clean and noisy copies. They are
mostly clipped or partial transcripts, as the Limitations note says.

![False-alarm rate by set: rules, base, r1, r2](docs/visualize/false-alarms-by-set.png)

**Misses: unanchored errors are the gap, mostly runways.** r2 misses 18 of 1,267 errors (1.4%), against
72 for r1: 12 unanchored, 4 value and 2 transpositions, and no callsign or `genuine` errors. Ten of
the 18 are runways and four are frequencies. Against r1 it catches 59 more errors (17 callsign,
16 unanchored, 14 transposition, 12 value). The rules engine misses every unanchored error by
design.

![Miss rate by error type: rules, base, r1, r2](docs/visualize/misses-by-error-type.png)

**Training data: balanced, but the clearances are missing.** Visualize sampled 5,000 rows of seed v2;
the full counts are below.
- **Balance:** match and mismatch are evenly split (7,968 / 7,887).
- **Common kinds:** flight levels (3,207 errors) and callsigns (2,412) dominate.
- **Rare kinds:** squawk (84) and QNH (138).
- **Missing kinds:** there are **no clearance errors at all** (landing, take-off, line-up, hold-short,
  direct-to).

The benchmark has 7 such errors: 6 real (`genuine`) and 1 planted unanchored error in `tower` (and its
noisy copy). r2 catches all of them, but that's too few to rely on, so it's listed under Limitations and is the first thing to add to the next seed.

![Error kinds in seed v2](docs/visualize/seed-v2-coverage.png)

## Limitations

- **No clearance errors in training:** seed v2 has none for landing, take-off, line-up, hold-short or
  direct-to (found with Visualize). The benchmark has 8, and r2 catches all of them, but that's too
  few to rely on.
- `tower` is a single airport's tower (runway 31/13 dominates); `radar` covers flight levels,
  headings and frequencies. Report them separately.
- `genuine` is small (19). 13 of its errors were found among pairs the rules engine
  flagged, which inflates the rules engine's score there. Eight come from training sessions;
  those pairs themselves are excluded from the seed data.
- Planted readbacks almost always contain a digit (planting needs an echoed value), so a
  "no digits means match" shortcut exists. It's small (about 94% of real readbacks contain
  digits too), but check per-type recall rather than the headline alone.
- Omitted readback items aren't scored. Pilots legitimately shorten readbacks, and checking
  omissions needs a phraseology decision first.
- The ATCO2 blind set is small (149) and has only one genuine error; most of its errors are
  planted. Report it as a generalisation check, not a headline.

## Provenance and licences

- **Data:** UWB-ATCC (University of West Bohemia), CC BY-NC-SA 4.0. Everything under `data/`
  is derived from it and shared under the **same licence** ([`data/LICENSE.md`](data/LICENSE.md)). Split IDs: moonshine-ai, CC BY-NC-SA 4.0.
- **Code:** MIT ([`LICENSE`](LICENSE)), written for the Adaptive Intelligence Challenge.
- **Prior work:** it uses [Readback](https://github.com/ROHITCRAFTSYT/readback) (same author,
  October 2026), pinned by commit, as tooling (pair mining, value/callsign error planting,
  normaliser) and as the rule-based baseline. No Readback training data, models or test sets
  are reused.
