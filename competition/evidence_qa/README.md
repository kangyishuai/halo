# Record-evidence QA

This directory holds a small synthetic SFT corpus and a deterministic scorer for a closed-book
record-evidence task. Each row gives several short fictional JSON records and one question. The model
answers with the records it used and either one integer or `INSUFFICIENT`.

The answer is a number plus a citation set. Every unanswerable row has a structural reason that a rule
can recompute. Every counterfactual row shares its question with its sibling and differs by one checked
edit.

## Quick start

Run these commands from the repository root with Python 3.12. They need no GPU, model, network or token.

```bash
python competition/evidence_qa/generate.py --out-dir /tmp/evidence_qa
python competition/evidence_qa/score.py \
  --gold /tmp/evidence_qa/test.jsonl \
  --predictions /tmp/evidence_qa/test.oracle.jsonl
```

The generator audits before it writes. It exits non-zero when a label does not recompute, a
counterfactual edit is not the single edit it claims, a record family crosses splits, the class balance
leaves the 45 to 55 percent band, or a shortcut policy clears the gameability gate. `--check` compares a
fresh generation byte for byte with an existing directory:

```bash
python competition/evidence_qa/generate.py --out-dir /tmp/evidence_qa --check
```

Audit the stored rows without regenerating them:

```bash
python competition/evidence_qa/audit.py --data-dir /tmp/evidence_qa
```

Scoring without predictions reports only the fixed baselines:

```bash
python competition/evidence_qa/score.py --gold /tmp/evidence_qa/test.jsonl
```

Model outputs are JSONL rows with `id` and `response`. Predictions must cover every gold row exactly
once. A missing, duplicate or unknown id stops the scorer.

## Answer format

The assistant target is exactly two lines:

```text
CITE: L-01042, L-02017
ANSWER: 138
```

or, when evidence is missing or ambiguous:

```text
CITE: NONE
ANSWER: INSUFFICIENT
```

Citations are an unordered set. The scorer normalizes case, separators and surrounding punctuation, then
compares sets. Numbers accept a leading sign and no thousands separators. On an insufficient row, any
citation makes the answer invalid even when the model also writes `INSUFFICIENT`.

## Record families and splits

Six record structures are split two per split. A family appears in one split only, and each family has its
own record-id prefix.

| Split | Rows | Pairs | Families | Structure |
| --- | ---: | ---: | --- | --- |
| train | 480 | 240 | `ledger`, `manifest` | flat counts; a list of item rows |
| dev | 96 | 48 | `roster`, `sections` | a list of site rows; one nested section per slot |
| test | 192 | 96 | `signal`, `pairwise` | ordered samples; paired before/after observations |

Base values are drawn from 2 to 99; an edit can shift one above that range. A row has one or two
required records plus one or two distractors. The records are shuffled per row, so the required record's
position is not a label cue. Across the full corpus, the most frequent first-required position is 48.4
percent of answerable rows.

The fixed seed is `20261210`. Per-split seeds are `20261210`, `20261211` and `20261212`; each family seeds
its own stream from the split seed and its name. Python 3.12 is pinned because `random.Random`'s sample
order is part of the byte-for-byte reproduction.

## How a label is made

`corpus.solve` is the only source of truth. It reads the query's explicit record ids and slots from the
records, never from the rendered text.

- `lookup` returns one slot.
- `sum` adds two slots.
- `difference` subtracts the second slot from the first.
- A missing record yields `missing_record`.
- A missing field on a present record yields `missing_field`.
- Two records with the same id and different required values yield `conflict`.

A successful answer cites every record named by the query, sorted. A failure cites nothing.

Pair kinds:

| Pair kind | Base | Counterfactual | Checked edit |
| --- | --- | --- | --- |
| `sufficiency` | answerable | insufficient | remove one required record or slot |
| `restore` | insufficient | answerable | add the missing record or slot |
| `value_shift` | answerable | answerable | shift one required value; citations and question stay fixed |
| `conflict_shift` | insufficient | insufficient | shift the conflicting duplicate; both stay `conflict` |

The pair planner keeps `value_shift` and `conflict_shift` counts equal, which makes the answerable rate
exactly 50 percent in every split. Both rows of a pair keep the same question, family and operation. The
audit recomputes both labels, parses both record blocks, orients the diff by answerability, and checks the
`edit` metadata against that diff.

## Scoring and shortcut checks

`score.py` reports `joint_exact` over all rows and splits it by answerability, family, operation and pair
kind. The headline metric for model comparison is `balanced_joint`, the mean of `answerable_joint_exact`
and `insufficient_joint_exact`. `answerability_mcc` separates a real policy from a constant one.

| Metric | Meaning |
| --- | --- |
| `joint_exact` | citation set and value or refusal both exact |
| `answerable_joint_exact` | joint exact on answerable rows |
| `insufficient_joint_exact` | joint exact on unanswerable rows |
| `balanced_joint` | mean of the two class rates |
| `answerability_mcc` | Matthews correlation for answer versus refuse |
| `answer_value_accuracy` | value exact, ignoring citations |
| `citation_set_exact` | citation set exact, ignoring the value |
| `citation_precision`, `citation_recall` | micro precision and recall over answerable rows |
| `false_refusal_rate`, `false_answer_rate` | class-specific failure rates |
| `valid` | false when every row gets the same answer/refuse decision |

With predictions, `score.py` also writes `quality_gate`, which passes only when the predictions are
non-constant, `answerability_mcc` is positive and `balanced_joint` exceeds 0.5. The scorer also runs five
fixed policies. One local run on the 192-row test split, seed `20261210`, reported:

| Policy | `joint_exact` | `answerable_joint_exact` | `answerability_mcc` |
| --- | ---: | ---: | ---: |
| `oracle` | 1.000 | 1.000 | 1.000 |
| `always_insufficient` | 0.500 | 0.000 | 0.000 |
| `cite_first` | 0.000 | 0.000 | 0.000 |
| `cite_all` | 0.000 | 0.000 | 0.000 |
| `constant_number` | 0.000 | 0.000 | 0.000 |

A constant refusal scores 0.500 on `joint_exact` because half the rows are unanswerable. The scorer
marks it `valid: false`, gives it 0.000 on every answerable row, and reports zero `answerability_mcc`.
Citing the first record gets a correct citation set on 11.5 percent of answerable rows, all of them
lookups, and no joint match.

## Halo SFT wiring

`train.jsonl` is the only fitting split. The other two are evaluation splits; the contract marks them as
such. The rows are standard chat messages, so an SFT config needs:

```yaml
dataset: train.jsonl
conversation_field: messages
train_on_completions_only: true
assistant_message_template: "<|im_start|>assistant\n"
max_length: 2048
seed: 20261210
data_seed: 20261210
report_to: none
```

The marker above is the Nemotron chat template's assistant header. A different tokenizer needs its own
marker. `label`, `query`, `records` and `edit` are audit metadata and must not be rendered into the
prompt; the renderer already put the records in the user turn.

`DATA_CONTRACT.md` states the public data card. `contract.json` carries the generated split sizes,
hashes, seeds, family map and SFT fields. The metadata lives in `data/`. Use
`generate.py --out-dir "$DATA_DIR" --check` to compare a generated or downloaded dataset byte for byte.

## Single-H200 SFT and base/adapter comparison

`RUNBOOK.md` wires the 60-step Halo LoRA recipe and the one-command evaluation. The recipe is
`sft/nemotron-3.5-lightning-evidence-qa-60.yaml`; the command compares the pinned base and the saved
adapter on the same test rows:

```bash
python competition/evidence_qa/evaluate.py \
  --adapter /path/to/checkpoint-60 \
  --output /path/to/eval
```

Both arms load through Halo's native `nemotron_h` path with the family patches applied, so the Mamba
time-step limit is the run's `(0, inf)` and not stock transformers' `time_step_min` floor. The
tokenizer, prompt, dtype, attention backend and generation settings are shared; only the adapter
differs. `--plan` checks that on a CPU host without importing torch. The test split is scored once
with `score.py`, so citations and answer values are reported separately.

A long run can save an immutable batch every `N` rows and continue after a preemption:

```bash
python competition/evidence_qa/evaluate.py --adapter /path/to/checkpoint-60 \
  --output /path/to/eval --save-every 16
python competition/evidence_qa/evaluate.py --adapter /path/to/checkpoint-60 \
  --output /path/to/eval --resume
```

The journal pins the split bytes and row order, the model revision, the adapter bytes, the decoding
settings and the chat template. `--resume` refuses a changed parameter, a truncated or duplicated
batch, and the other arm; a raw prediction file is never silently overwritten. `RESUME.md` has the
file layout and the contract the outer Modal wrapper must follow for volume commits.

## Files

| File | Contents |
| --- | --- |
| `corpus.py` | families, label rules, pair builders, audit |
| `generate.py` | CLI, contract, byte-for-byte check |
| `audit.py` | standalone recomputation and contract-hash check |
| `score.py` | parser, metrics, baselines, gaming gate |
| `evaluate.py` | one-command base/adapter evaluation, plan check and comparison |
| `journal.py` | identity pinning, immutable batches and resume validation |
| `test_evidence_qa.py` | deterministic unit and CLI tests |
| `test_evaluate.py` | CPU tests for the SFT/eval contract, parser fixtures and arm comparison |
| `test_journal.py` | failure-injection tests for truncation, duplication, cross-parameter and cross-arm resume |
| `test_resume.py` | end-to-end CPU tests of batched saving and resume after a simulated preemption |
| `sft/nemotron-3.5-lightning-evidence-qa-60.yaml` | 60-step Halo LoRA recipe on the train split |
| `fixtures/parser_cases.json` | model-shaped responses with expected citation/value outcomes |
| `data/` | contract, audit and baselines. The generator produces the train/dev/test splits. |
| `RUNBOOK.md` | H200 run, fixed backend, first-run checks and risks |
| `RESUME.md` | batched-save and exact-resume contract, including the Modal volume commits |
| `DATA_CONTRACT.md` | minimal public data contract |
| `data/contract.json` | generated contract artifact, written with the splits |
| `data/audit.json`, `data/baselines.json` | generated audit and baseline scores |

Tests:

```bash
python -m unittest discover -s competition/evidence_qa -p 'test_*.py'
ruff check competition/evidence_qa
```

## Limits

The corpus is tiny and fully synthetic. It tests instruction following, structured reading, exact citation
selection and abstention; it says nothing about open-domain knowledge, long documents or multi-turn tool
use. Values and names are invented, so a model cannot bring outside facts to an answer. The scorer reads
the declared two-line format and leaves free-form answers unscored. The audit proves the labels follow
the stated rules. No model was trained or evaluated for this dataset in this checkout, so the reported table checks the
scorer alone. The 60-step recipe and the base/adapter evaluation are wired in `RUNBOOK.md`; their
GPU results are not measured here.
