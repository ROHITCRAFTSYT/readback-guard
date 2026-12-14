---
license: cc-by-nc-sa-4.0
base_model: Qwen/Qwen3.5-4B
library_name: peft
pipeline_tag: text-generation
language:
  - en
tags:
  - lora
  - air-traffic-control
  - aviation-safety
  - readback
  - adaption
  - autoscientist
datasets:
  - Jzuluaga/uwb_atcc
---

# Readback-Guard r2

**The controller says "descend flight level one two zero". The pilot reads back "one four zero".** If no one
catches it, the aircraft levels off 2,000 ft from where the controller expects it. Readback-Guard reads the two
transcripts and answers `mismatch: flight_level, expected 120, heard 140`, with "Negative, flight level 120." as the reply.

The hard part is not catching errors but staying quiet when the readback is fine. Pilots shorten readbacks
all the time, and speech recognisers mangle them. A checker that cries wolf gets switched off.

| 2,874 test pairs built from real ATC radio, errors planted with exact labels (pooled UWB sets) | false alarms on correct readbacks | errors caught |
|---|---:|---:|
| Qwen3.5-4B, zero-shot | 39.3% | 90.6% |
| Qwen3.5-4B, 4 examples in the prompt | 56.9% | 97.6% |
| **Readback-Guard r2 (this model)** | **1.8%** | **98.6%** |

On the same 100-example samples of the four UWB sets, gpt-oss-20b and Qwen3.8-27B (4-shot) raise false alarms on 28–57% of
correct readbacks; r2 raises them on 0–3.2%. On a blind corpus from 6 airports it never saw, it catches 46 of 48 errors.

A LoRA adapter for [Qwen/Qwen3.5-4B](https://huggingface.co/Qwen/Qwen3.5-4B). It takes the controller's
instruction and the pilot's readback as text, which can include speech-recognition noise. It returns strict JSON:
`match`, `mismatch` or `unclear`, each wrong element with the expected and heard values, and what the controller should say.

Built on [Adaption](https://adaptionlabs.ai) for the Adaptive Intelligence Challenge (Adaption × HackCulture, 2026):
- **AutoScientist** trained it.
- **Adaptive Data** was run on the full training set and tested as a separate model (r3, see Training).
- **Visualize** located the errors that remain.

**Where it would sit:**
- **ATC training simulators:** score trainee readbacks automatically.
- **Audits of recorded radio:** flag exchanges for a human to review.
- **Later, a second check behind the controller.** It's text in, text out, so it needs a speech recogniser upstream.

> **Not for operational use.** This is a research model. It has not been certified or validated
> for live air traffic control, and it must not be the only check on a real readback.

## Links

| | |
|---|---|
| Adapter | [Hugging Face](https://huggingface.co/rohitcraftsyt/readback-guard-r2) · [Kaggle](https://www.kaggle.com/models/rohitcraftsyt/readback-guard-r2) |
| CPU version (GGUF, Q8_0) | [readback-guard-r2-gguf](https://huggingface.co/rohitcraftsyt/readback-guard-r2-gguf), the exact file behind the ATCO2 numbers |
| Benchmark | [readback-guard-benchmark](https://www.kaggle.com/datasets/rohitcraftsyt/readback-guard-benchmark): the UWB test sets, every stored prediction, the scores, the Adaptive Data measurement and the Visualize charts |
| Rerun | [walkthrough notebook](https://www.kaggle.com/code/rohitcraftsyt/readback-guard-r2-walkthrough): loads this adapter on a T4 and checks its answers against the stored predictions |

## Results

Recall is the share of wrong readbacks flagged. False alarms are the share of correct readbacks
flagged (`unclear` counts as flagged). Every model row uses the same zero-shot single-turn prompt (below),
greedy decoding and every example in each set (not a sample). The UWB and `genuine` columns ran in
fp16 on a Kaggle T4. The ATCO2 columns ran locally on CPU at Q8_0 (see below).

| recall / false alarms (%) | tower | radar | tower-noisy | radar-noisy | genuine | ATCO2 | ATCO2-noisy |
|---|---|---|---|---|---|---|---|
| Rules engine (Readback, Oct 2026) | 85.8 / 0.2 | 74.9 / 0.5 | 85.8 / 0.2 | 70.7 / 0.3 | 68.4 / 0 | 78.6 / 3.8 | 77.1 / 3.8 |
| Qwen3.5-4B base | 95.3 / 26.8 | 92.7 / 27.8 | 86.9 / 52.2 | 87.5 / 50.3 | 94.7 / 0 | 92.9 / 19.0 | 87.1 / 43.0 |
| Qwen3.5-4B base, 4-shot | 97.9 / 48.7 | 98.3 / 42.3 | 97.0 / 69.6 | 97.2 / 66.5 | 100 / 0 | – | – |
| Readback-Guard r1 | 99.4 / 5.2 | 95.8 / 6.4 | 94.7 / 4.9 | 86.1 / 6.7 | 100 / 0 | 97.1 / 7.6 | 94.3 / 6.3 |
| **Readback-Guard r2 (this model)** | **99.7 / 1.4** | **99.0 / 1.8** | **98.2 / 1.6** | **97.2 / 2.3** | **100 / 0** | **95.7 / 1.3** | **94.3 / 1.3** |

r2's F1 is 96.4–100% on every set, and localisation (naming the right element and both values)
is 97–98.5% on all but `genuine` (84%). It returned invalid JSON on 0% of requests.

- Against the base model, false alarms fall from 19–52% to 1.3–2.3% (every set but `genuine`, which
  has no correct readbacks), and recall rises on every set.
- It catches 154 of 166 `unanchored` errors (93%): an echoed value without its keyword, which the
  rules engine misses entirely.
- On **ATCO2** (7 airports and other transcribers, never trained on), it flags 1 of 79
  correct readbacks on each set. That is the only model here below the rules engine's 3.8%. On the clean set it
  misses one more error than r1 (67/70 against 68/70, a callsign).
- 46 of ATCO2's 149 pairs are from Prague, like UWB-ATCC. On the 103 pairs from the other 6 airports,
  r2 catches 46 of 48 errors (45 with noise) and flags 1 of 55 correct readbacks; the rules engine
  catches 34 of 48.
- r3, trained on an Adaptive Data version of the same seed, scored worse than r2 on every set; see
  Training.
- R4 and R5 add clearance rows from Adaptive Data's Invent a Dataset. They catch 99% of clearance
  errors (r2: 53.5%) but raise 1.3–3.7× r2's false alarms on the UWB sets, so r2 stays; see Training.

### Against bigger models (same examples)

The two larger models were run through Groq's free tier, which caps tokens per day, so they answered a
seeded sample of up to 100 examples per set. Every row below is scored on exactly those examples.
The base 4-shot prompt uses the same 4 examples as the large models.

| recall / false alarms (%) | tower | radar | tower-noisy | radar-noisy | ATCO2 |
|---|---|---|---|---|---|
| gpt-oss-20b, 4-shot | 90.7 / 28.1 | 97.3 / 47.6 | 83.7 / 42.1 | 94.6 / 57.1 | 84.0 / 18.0 |
| Qwen3.8-27B, 4-shot | 100 / 29.8 | 100 / 42.9 | – | – | – |
| Qwen3.5-4B base, zero-shot | 90.7 / 28.1 | 100 / 30.2 | 81.4 / 45.6 | 89.2 / 54.0 | 92.0 / 22.0 |
| Qwen3.5-4B base, 4-shot | 97.7 / 49.1 | 100 / 42.9 | 97.7 / 70.2 | 97.3 / 69.8 | – |
| **Readback-Guard r2** | **100 / 1.8** | **100 / 1.6** | **97.7 / 0.0** | **100 / 3.2** | **98.0 / 2.0** |

The bigger models catch errors about as well as the 4B base, and they raise about as many false alarms
(more on `radar`).
Examples in the prompt make it worse: the base model's false alarms rise from 39% to 57% with 4 examples.
Fine-tuning fixed the false alarms without losing recall.

### How sure are these numbers

Pooled over the four UWB sets (1,248 errors, 1,626 correct readbacks), with Wilson 95% intervals:

| | errors caught | false alarms |
|---|---|---|
| Qwen3.5-4B base, zero-shot | 90.6% [88.9–92.1] | 39.3% [37.0–41.7] |
| Readback-Guard r1 | 94.2% [92.8–95.4] | 5.8% [4.7–7.0] |
| **Readback-Guard r2** | **98.6% [97.7–99.1]** | **1.8% [1.2–2.5]** |

The table below covers only the examples where the two models disagree, pooled over the same four sets.
"r2 right" counts examples where r2 is right and the other model is wrong; "other right" counts the reverse.

| r2 against | r2 right | other right | McNemar exact p, every set |
|---|---:|---:|---|
| base, zero-shot | 728 | 19 | < 1e-33 |
| base, 4-shot | 927 | 19 | < 1e-43 |
| r1 | 128 | 9 | < 0.001 |
| r3 (Adaptive Data) | 129 | 11 | < 0.001 |

On ATCO2 the same comparison with the base model is 17 against 1 (clean) and 42 against 4 (noisy).
The `genuine` set is too small to separate the models: 19/19 has a 95% interval of 83–100%.

### The benchmark

| set | examples | errors | what it is |
|---|---:|---:|---|
| `tower` | 762 | 337 | UWB-ATCC published test sessions: real pairs plus planted errors |
| `radar` | 675 | 287 | 20% of UWB-ATCC training sessions held out by hash: flight levels, headings, frequencies |
| `*-noisy` | same | same | label-preserving speech-recognition noise (fillers, stutters, ICAO digits, numerals) |
| `genuine` | 19 | 19 | real readback errors found in the corpus and reviewed by hand |
| `ATCO2` | 149 | 70 | ATCO2 1-hour test set, hand-paired and reviewed: a blind second corpus |

Pairs are real controller → pilot exchanges. Errors are planted with exact labels (wrong value,
wrong callsign, digit transposition, echoed value without its keyword), so scoring is exact, with no
LLM judge. Training, `radar` and `tower` sessions don't overlap. The sets are frozen and hashed.
ATCO2's terms don't allow sharing derived data, so that set stays local and was answered on CPU
by this adapter merged and quantised to Q8_0 (llama.cpp). On 9 test requests those answers were
identical to the fp16 GPU answers.

## Use

The model was trained on one user turn: the instructions below, a blank line, then
`Controller: …` and `Pilot: …`. Turn thinking off. `prompt.txt` in this repository holds the instructions exactly.

```python
import json, torch
from huggingface_hub import hf_hub_download
from peft import PeftModel
from transformers import AutoTokenizer, Qwen3_5ForConditionalGeneration

repo = "rohitcraftsyt/readback-guard-r2"
tok = AutoTokenizer.from_pretrained("Qwen/Qwen3.5-4B")
# float16 on GPUs without bfloat16 (e.g. a T4); the reported numbers used float16.
base = Qwen3_5ForConditionalGeneration.from_pretrained(
    "Qwen/Qwen3.5-4B", dtype=torch.bfloat16, device_map="auto"
)
model = PeftModel.from_pretrained(base, repo).eval()
instructions = open(hf_hub_download(repo, "prompt.txt"), encoding="utf-8").read().strip()

controller = "csa seven two charlie descend flight level one two zero"
pilot = "descend flight level one four zero csa seven two charlie"
messages = [
    {"role": "user", "content": f"{instructions}\n\nController: {controller}\nPilot: {pilot}"}
]
ids = tok.apply_chat_template(
    messages,
    add_generation_prompt=True,
    enable_thinking=False,
    return_tensors="pt",
    return_dict=True,
).to(model.device)
out = model.generate(**ids, max_new_tokens=400, do_sample=False)
print(json.loads(tok.decode(out[0, ids["input_ids"].shape[1] :], skip_special_tokens=True)))
# {'verdict': 'mismatch', 'errors': [{'kind': 'flight_level', 'expected': '120', 'heard': '140'}],
#  'action': 'Negative, flight level 120.'}
# With the correct readback ("descend flight level one two zero ...") it returns
# {'verdict': 'match', 'errors': [], 'action': ''}
```

Checked on a Kaggle T4 (float16) with transformers 5.24.1, peft 0.22.0 and torch 2.11: the output
above is what it printed. The model needs about 9 GB of memory in 16-bit.

Output schema:

```json
{"verdict": "match" | "mismatch" | "unclear",
 "errors": [{"kind": "<element>", "expected": "<controller value>", "heard": "<pilot value>"}],
 "action": "<what the controller should say, or empty>"}
```

`kind` is one of: flight_level, altitude, heading, speed, squawk, frequency, qnh, runway,
cleared_to_land, cleared_for_takeoff, line_up, hold_short, direct_to, callsign.

## Training

- **Data:** seed v2, 15,855 prompt/completion rows from 830 UWB-ATCC training sessions. It holds real
  pairs with planted errors of every type, correct readbacks that leave something out (callsign or
  airline name dropped, one element dropped, a frequency read back in part), labelled `match`,
  and a noisy copy and a numeral copy of each. The labels are exact, so the seed was uploaded in raw mode.
- **Adaptive Data, step 1: an audit on a sample.** The labels here are exact, so any rewrite has to keep
  them. Before trusting Adaptive Data with the whole seed, we measured what it does to them.
  - **Setup:** a 1,095-row stratified sample of the seed, with prompt rephrasing off and a blueprint
    asking for the labels to be copied.
  - **Adaption's grade:** completion quality up 16%.
  - **Labels:** 35.5% of the rows came back with a different label. 219 of 574 correct readbacks
    were relabelled as errors, and 165 errors changed.
  - **Kept:** a deterministic check kept 705 rows with exact labels and an ICAO-style reply. The
    reply isn't scored, so r2 wasn't trained on them. r3 (below) tested that on the full seed.
  - **Details:** `adaption-evaluation.json` and `lock-report.json` in the
    [benchmark](https://www.kaggle.com/datasets/rohitcraftsyt/readback-guard-benchmark).
- **AutoScientist:** 3 iterations, target win rate 0.7; best 0.671. The best iteration used LoRA r64, α128,
  dropout 0.1, on q/k/v/o and gate/up/down projections; 2 epochs, lr 1e-4.
  - **About the win rate:** it is a pairwise judgement on prompts drawn from the training data, not an
    accuracy, so it can't tell whether a verdict is exactly right. We picked the model on the exact
    benchmark, not on the win rate. r3 below shows why: its win rate was slightly higher (0.673), but it was worse on every set.
- **r1 → r2:** r1 was trained on seed v1 (5,198 rows), which had no partial-readback matches and no
  numeral copies. Its false alarms on the UWB sets were 5–7%, and radar-noisy recall was 86%. Seed v2 targets both gaps.
- **Adaptive Data, step 2 (r3): the full seed, with a label lock. It lost to r2.**
  - **Data:** all 15,855 rows of seed v2 went through Adaptive Data (Adaption's score 8.0 → 8.6).
    It changed 35.2% of the labels, about the same as on the sample. A rewritten reply was kept only if its verdict
    and errors matched the gold label exactly (10,132 of the 15,665 rows returned); every other row
    kept the seed v2 reply. So r3's labels are identical to r2's. The only difference is the `action`
    text in 5,239 error rows: a longer, ICAO-style reply (47 characters on average, against 34).
  - **Training:** AutoScientist with the same settings; best win rate 0.673 (r2: 0.671). The best iteration
    used LoRA r32, α64, 4 epochs; its final training loss was 0.04 (r2: 0.0001).
  - **Result (r2 → r3):** false alarms on the UWB sets 1.4–2.3% → 4.2–7.5%; radar-noisy recall
    97.2% → 88.9%; genuine errors 19/19 → 17/19; unanchored errors 154/166 → 140/166; ATCO2 false
    alarms 1/79 → 4/79. Recall fell for every error type. JSON stayed 100% valid.
  - **Why r2 stays:** r3 failed every gate check against r2. A higher win rate didn't mean a better
    checker: the labels were the same, yet r3 got the verdicts wrong more often. The longer replies
    and AutoScientist's different configuration both changed, and one run can't separate the two.
  - **Details:** `seed-v3-*.json`, `results-r3*.json` and `pred-r3-*` in the
    [benchmark](https://www.kaggle.com/datasets/rohitcraftsyt/readback-guard-benchmark).
- **Adaptive Data, step 3 (R4 and R5): clearance errors from Invent a Dataset. They fixed clearances but lost to r2 on false alarms.**
  - **Why:** Visualize found no clearance errors in the seed (below). We built a `clearance` test set
    from real UWB test pairs where the pilot reads back a clearance: 471 examples, 260 with a planted
    wrong clearance, runway or holding point, plus a noisy copy. r2 catches 53.5% of them.
  - **Data (seed v4):** seed v3 plus 1,129 clearance exchanges from Adaptive Data's Invent a Dataset.
    A deterministic check re-derived each label from the text. A row was kept only if that label agreed with
    Invent's: 1,050 of 1,500 in the main run. Of the 450 rejects, 230 disagreed with Invent's label, mostly
    because Invent marked correctly shortened callsigns or "lining up" as errors; 220 couldn't be labelled
    with certainty. Each kept row got a noisy and a numeral copy, 19,242 rows in all.
  - **Training:** AutoScientist, Tiny defaults, up to 5 iterations. R4's best win rate was 0.721
    (LoRA r32, lr 3e-5). R4-div, the same plus 2,000 general diversity rows, reached 0.704.
    r2's recipe pinned on seed v4 reached 0.656.
  - **Result (r2 → R4):** clearance recall 53.5% → 98.8–99.2%, but UWB false alarms 1.4–2.3% → 3.5–6.7%.
    The new false alarms are real shortcut readbacks: short frequencies ("one nine" for 121.9) and
    shortened callsigns. Invent's rows are word-perfect, so the model learned a stricter standard than
    real pilots use.
  - **R5 (seed v5):** seed v4 plus 590 examples built locally from seed v2 training pairs. 327 are correct
    shortened-frequency readbacks, and 263 have an error planted inside the shortened form. Each one also
    got a noisy and a numeral copy, 21,012 rows in all. The best win rate was 0.680 (LoRA r64, lr 1e-4,
    5 epochs). False alarms on our validation set fell from R4's 4.2% to 0.4%, clearance recall stayed at
    98.8%, and no set lost more than 2 points of recall. UWB false alarms were still 3.1–3.4%. Two other
    R5 runs stayed below r2's win rate.
  - **Why r2 stays:** we fixed the gate before scoring the runs: ship the highest win rate above r2's 0.671,
    but only with false alarms no worse than r2 on all four UWB sets. Every run with a higher win rate
    failed the false-alarm half. Each win rate comes from that run's own held-out split, so runs trained
    on different data aren't compared on the same examples.
  - **Details:** `clearance*.jsonl`, `results-r4*.json`, `results-r5.json`, `results-*-clearance.json` and
    `pred-r4-*`, `pred-r5-*` in the [benchmark](https://www.kaggle.com/datasets/rohitcraftsyt/readback-guard-benchmark).
- **Checked with Visualize** (after training, on the seed and on a per-example error table; no ATCO2):
  - **False alarms:** r2 removes 610 of the base model's 639. The 29 left are mostly clipped or
    partial transcripts.
  - **Misses:** 12 of r2's 18 misses are unanchored errors, 10 of the 18 on runways.
  - **Coverage:** the seed has no clearance errors (landing, take-off, line-up, hold-short, direct-to).

## Limitations

- Text in, text out: it needs a speech recogniser upstream, and its accuracy depends on that recogniser.
- 8 of the 19 `genuine` errors come from UWB-ATCC training sessions, 3 of which are in the seed.
  Those pairs themselves are excluded from the seed, but the sessions aren't held out.
- Most errors in the benchmark are planted. Only 19 (`genuine`) plus 1 in ATCO2 are real, so real-world
  recall is less certain than the table suggests.
- UWB-ATCC is Czech airspace in English. `tower` is dominated by one airport's runway 31/13.
- An element the pilot leaves out is not checked. Pilots legitimately shorten readbacks, and
  checking that needs a phraseology decision first.
- Some remaining false alarms come from clipped reference transcripts, not the model.
- No clearance errors (landing, take-off, line-up, hold-short, direct-to) were in training. r2
  caught all 7 in the benchmark (6 in `genuine`, 1 in `tower` and its noisy copy), but on the larger
  `clearance` test set built later it catches only 53.5% (see R4 and R5 under Training).
- An audit after release found 5 of the 643 benchmark error labels with the wrong element: 3 name
  the wrong kind (a ground frequency as `hold_short`, a runway as `frequency`, a callsign as
  `frequency`), and 2 merge a flight level with the climb rate after it into one value (24 rows in
  the seed do the same). Every verdict is right, so recall and false alarms don't change. The sets
  stay frozen; correcting the 5 would raise r2's localisation by at most 0.4 points.

## Licence and provenance

- **Adapter weights:** CC BY-NC-SA 4.0. They are trained on data derived from UWB-ATCC (University of
  West Bohemia, CC BY-NC-SA 4.0), so they keep its non-commercial, share-alike terms.
- **Base model:** Qwen/Qwen3.5-4B (Apache 2.0); not included here, so download it separately.
- **Session-disjoint splits:** moonshine-ai, CC BY-NC-SA 4.0.
- **ATCO2:** used only to evaluate; no ATCO2-derived text is included.
- **Prior work:** the rule-based baseline and the error-planting tools come from Readback (same
  author, October 2026). No Readback training data, models or test sets are reused.
