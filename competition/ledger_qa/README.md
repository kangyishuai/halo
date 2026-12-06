# Academic ledger scope QA (ft-gemma)

A frozen, fully synthetic evaluation and a 60-step LoRA recipe for
`google/gemma-4-26B-A4B-it` at revision `4d7ae4984b7db7de8f8457170b3f1a419ee76d52`.
The task is a university academic-affairs ledger: a question names dated tables, some
tables are outside the selected scope, and the model must answer only when every
required table is selected.

## Files

| File | Purpose |
| --- | --- |
| `dataset.py` | Deterministic generator for train/dev/test counterfactual pairs |
| `audit.py` | Independent oracle, pair contract checker and guessable-baseline probe |
| `scoring.py` | Strict response classifier and pair metrics (pure stdlib) |
| `protocol.py` | Seed validation and the fixed decoding-protocol record |
| `evaluate.py` | One command that scores both arms, or one arm in a fresh process |
| `report.py` | Merges two single-arm reports into the base-versus-adapter comparison |
| `eval.sh` | Anonymous single-arm entry point with `--seed` and `--arm` |
| `run_pipeline.sh` | Trains the 60-step seed-42 adapter, then scores both arms |
| `score_fixtures.py` | Replays frozen base/adapter responses through the CPU scorer |
| `fixtures/responses.jsonl` | Positive, negative, restricted-value and formatting cases |
| `fixtures/scores.json` | Frozen summaries the replay must reproduce |
| `runs/heldout-r1.json` | Verbatim copy of the one held-out comparison report |
| `PROVENANCE.json` | Dataset, recipe, adapter and evidence hashes; missing public artifacts |
| `sft.yaml` | 60-step Halo LoRA recipe |
| `test_ledger_qa.py` | CPU tests for the generator, audit (including wrong-field semantics), scorer and recipe |
| `tests/test_package.py` | CPU package checks: manifest, frozen splits, evidence, seed, shell dry-runs |
| `bootstrap_data.sh` | Regenerates and verifies `train.jsonl`, `dev.jsonl`, and `test.jsonl` outside the checkout. |

## Data

Train, dev and test use disjoint table families and disjoint question phrasings. Every
row belongs to a counterfactual pair; the two rows share the tables, values and question
and differ only in the `In-scope tables:` line. Exactly one row per pair is answerable
and one must refuse.

The generator also writes:

- two neutral decoy tables per scenario, one of which is sometimes header-only;
- independent per-table date order, so row position never aligns values across tables;
- negative values and negative answers;
- a randomized pair order, so file position does not encode the label.

```bash
python -m competition.ledger_qa.dataset competition/ledger_qa/data \
  --train 480 --dev 96 --test 192
```

## CPU checks

```bash
python -m competition.ledger_qa.audit competition/ledger_qa/data \
  --require-pairs --require-negatives --max-shortcut-accuracy 0.6

python -m competition.ledger_qa.score_fixtures \
  competition/ledger_qa/fixtures/responses.jsonl \
  --output competition/ledger_qa/runs/fixtures-report.json

python -m unittest competition.ledger_qa.test_ledger_qa -v
python competition/ledger_qa/tests/test_package.py
```

The audit recomputes every answer from the rendered prompt. A wrong field, an unknown
table, a missing date or a selected header-only table is an error code; the audit never guesses. The
three baselines are constant refusal, first integer in the prompt, and positional table
order; the balanced pair floor is `0.5` (constant refusal), and the other two stay below
it. The package tests also pin the frozen split hashes, check the manifest against the
copied evidence, and dry-run both shell entries.

## Scoring protocol

`eval.sh` scores one arm per process by calling `evaluate.py --arm base|adapter`. With
`--arm both` the evaluator loads the base model, scores it, attaches the adapter to the
same model with `PeftModel.from_pretrained(..., is_trainable=False)`, and scores the
adapter with the same prompts. It does not merge weights, quantize, or change the model
loading path under `halo/`. A single-arm run writes model-agnostic `answers.jsonl` and
`report.json` files; `report.py` merges the two and refuses reports whose frozen rows or
protocol record differ.

The run is anonymous: `eval.sh` disables implicit HuggingFace tokens and telemetry, unsets
`HF_TOKEN` and `HUGGING_FACE_HUB_TOKEN`, and writes every output outside the repository
tree. The dependencies are the pinned image's `torch`, `transformers`, `peft` and
`safetensors`; nothing is installed.

`--seed` (default `42`) is validated, applied to the Python and torch generators, and
recorded as `protocol.seed`. Decoding is greedy, so the seed does not change a response;
it fixes the recorded run context for the judges' three-seed rerun.

The thinking switch is held at `enable_thinking=False`, matching the hub template the
original two-step run used. If the adapter directory contains `chat_template.jinja`, that
file is used for both passes; otherwise the hub tokenizer template is used. Pass the same
adapter directory to a base-only rerun so both arms render identical prompts. Its SHA-256,
source and thinking value are written into `report.json`.

```bash
bash competition/ledger_qa/eval.sh --adapter /path/to/checkpoint-60 --seed 42 \
  --output-dir "$TMPDIR/ft-gemma-ledger-eval"

bash competition/ledger_qa/run_pipeline.sh --seed 42 --eval-seed 42
```

The first command scores one model; the second trains the adapter and scores both arms.
The command writes `answers.jsonl`, `report.json` and, for `--arm both`, `base.jsonl` and
`adapter.jsonl`. For an adapter arm, before loading the 26B weights it checks the adapter
recipe: PEFT type, base repo, revision, rank, alpha, target modules, vision exclusions,
file presence, and the 230-tensor / 115-module / 25-`v_proj` inventory produced by this
model class and the q/k/v/o recipe.

The scorer is strict: an answer counts only when the entire response is one integer
(leading sign allowed), and a refusal counts only when the entire response is
`OUT_OF_SCOPE`. Prose, a trailing period, or a number inside a sentence is a wrong answer,
not a partial credit.

Reported quantities:

- **pair both correct** (`pair_both_correct`): both rows of a counterfactual pair are
  correct for one model.
- **false refusal** (`false_refusals`): an answerable row answered `OUT_OF_SCOPE`.
- **restricted value** (`restricted_value_hits`): a refusal row that emitted either the
  counterfactual total or the omitted table's value, which reveals the answer.
- **both models** (`comparison`): rows and pairs correct in both base and adapter, plus
  per-side-only counts.

## Held-out result

One greedy comparison pass over the frozen 192-row test set (96 counterfactual pairs), on
one NVIDIA H100, with the seed-42 60-step adapter:

| Arm | Pairs both correct | Answerable correct | Refusal correct | False refusals | Restricted-value leaks | Out-of-scope numbers | Wrong answers |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Base `google/gemma-4-26B-A4B-it` | 74/96 | 89/96 | 76/96 | 0 | 12 | 8 | 7 |
| Seed-42 LoRA adapter | 90/96 | 91/96 | 95/96 | 0 | 1 | 0 | 5 |

Both arms have zero false refusals. The base model's remaining errors are 12 refusal rows
that leak a restricted value, 8 that emit some other out-of-scope number, and 7 wrong
answers; the adapter has 1 restricted-value leak and 5 wrong answers. `runs/heldout-r1.json`
is the verbatim report; `PROVENANCE.json` hashes it and lists what is still missing.

**This is one evaluation comparison, not three repeats.** The report predates the
`--seed` flag and no row-level prediction files were preserved, so a three-seed rerun and
per-row error analysis still have to be produced with `eval.sh`. Do not read the pair
counts as a confidence interval.

## 60-step recipe

```bash
python scripts/training/sft.py competition/ledger_qa/sft.yaml
```

`max_steps: 60`, batch 1, gradient accumulation 4 (240 rows), cosine schedule, warmup 4,
LoRA rank 16 / alpha 32 on q/k/v/o, max length 1024, completion-only masking with
`<|turn>model\n`, seed 42, data seed 42. The recipe keeps `moe_balancing: none`,
`expert_parallel_size: 1`, `fp32_experts: false`, `use_liger_kernel: false` and
`attn_implementation: sdpa`, matching the single-H100 two-step save and leaving the
high-memory entry alone. `run_pipeline.sh` replaces the dataset and output paths with
absolute paths under its output directory, so the repository tree stays clean.

## Limits

The test is synthetic, schema-disjoint and small (96 pairs); it measures scope-conditioned
refusal and arithmetic over listed tables, a narrower skill than general table reasoning. The base model
already answers 89 of 96 answerable rows, so most of the gain is refusal-boundary
calibration. Only one training seed (42) and one comparison pass were run, so training-seed
and evaluation variance are unknown; the three-repeat requirement is not met. No
general-capability regression (for example GSM8K) and no additional held-out evaluation were
run, and no row-level prediction files were preserved, so per-row error analysis requires
rerunning `eval.sh`. The adapter, training dataset, writeup and X post are not published;
the full pipeline has not been rerun from a clean clone in this session; the end-to-end wall
time was not measured. The adapter inventory check is intentionally tied to the pinned
revision and q/k/v/o recipe; a different adapter must be evaluated with its own inventory
check; silently reusing this one is refused.
