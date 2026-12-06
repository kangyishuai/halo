# halo-evidence-qa 1.0.0 data contract

A publishable, synthetic SFT corpus for closed-book record-evidence selection and numeric answering. This card
is the publishing contract; `contract.json` is the generated copy with hashes.

## Identity

| Field | Value |
| --- | --- |
| Name | `halo-evidence-qa` |
| Version | `1.0.0` |
| License | Apache-2.0 |
| Provenance | generated locally by `competition/evidence_qa/generate.py` |
| Content | fictional short JSON records, questions, labels, audit metadata |
| Personal data | none |
| Model outputs or scraped text | none |
| Intended use | Halo SFT for structured reading, exact citation and abstention |
| Fixed corpus seed | `20261210` |
| Python | 3.12 |

The corpus is model-agnostic. It was built for the White Circle Halo Competition's `ft-nemotron` track,
whose target base model is `nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16`; the data itself carries
no model weights, tokenizer-specific text or evaluation of that model.

## Splits

| Split | Rows | Pairs | Families | Seed |
| --- | ---: | ---: | --- | ---: |
| train | 480 | 240 | `ledger`, `manifest` | 20261210 |
| dev | 96 | 48 | `roster`, `sections` | 20261211 |
| test | 192 | 96 | `signal`, `pairwise` | 20261212 |

Every split is 50 percent answerable. A record-structure family appears in exactly one split. Record-id
prefixes follow the family (`L`, `M`, `R`, `S`, `G`, `P`) and a five-digit suffix. No record or prompt is
shared across splits.

## Row schema

The released JSONL rows carry these fields:

| Field | Use | In the prompt |
| --- | --- | --- |
| `id` | row identity | no |
| `split`, `family`, `pair_id`, `pair_role`, `pair_kind`, `operation` | grouping and audit | no |
| `messages` | system, user, assistant turns | this is the only model input |
| `label` | `status`, `answer`, `citations`, `reason` | no |
| `query` | operation plus required record ids and slots | no |
| `records` | the JSON objects rendered in the user turn | yes, through `messages` |
| `edit` | counterfactual edit metadata, or null | no |

A loader must select `messages` and must not append `label`, `query`, `records` or `edit`. Training uses
`train.jsonl`. `dev.jsonl` selects checkpoints. `test.jsonl` is scored once; its labels are public so a
third party can rescore a published prediction file.

The assistant target is:

```text
CITE: <comma-separated record ids, or NONE>
ANSWER: <integer, or INSUFFICIENT>
```

Citations are a set. `INSUFFICIENT` requires `CITE: NONE`. An unanswerable row names its reason in
`label.reason`: `missing_record`, `missing_field` or `conflict`.

## Halo SFT fields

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

The assistant marker is the Nemotron chat template header. A different tokenizer needs its own marker.
The prompt is short; 2048 tokens leaves room for the system message, four records and two answer lines.

## Evaluation

The scorer is `competition/evidence_qa/score.py`. It needs no model or network.

```bash
python competition/evidence_qa/audit.py --data-dir .
python competition/evidence_qa/score.py \
  --gold test.jsonl --predictions predictions.jsonl --output score.json
```

`audit.py` recomputes every label and counterfactual from the stored rows, checks the family split and
compares each split hash with `contract.json`.

The primary comparison metric is `balanced_joint`, the mean of `answerable_joint_exact` and
`insufficient_joint_exact`. A useful model has a positive `answerability_mcc`; a constant answer or
refusal has zero MCC and is marked `valid: false`. Report `false_refusal_rate`, `false_answer_rate`,
`citation_set_exact` and the by-family breakdown beside the headline. With predictions, the scorer writes
`quality_gate`, which passes only when the predictions are non-constant, MCC is positive and
`balanced_joint` exceeds 0.5. Run a model at three sampling seeds and report the mean and spread; the
corpus seed stays fixed.

`evaluate.py` runs the pinned base and a saved adapter on `test.jsonl` in one command and writes both
scores plus a comparison; `RUNBOOK.md` has the command, the fixed backend and the H200 recipe.

The generator's own gate rejects a corpus when the oracle does not score 1.0, a constant refusal answers
any answerable row, a first-id policy joins, or citing every record matches a citation set. The published
`baselines.json` holds the seed-`20261210` test scores.

## Publication checklist

1. Publish `train.jsonl`, `dev.jsonl`, `test.jsonl`, `contract.json`, `audit.json` and `baselines.json`
   together, or state which files are withheld.
2. Put the SHA-256 of each split in the dataset card. `contract.json` holds the generated values.
3. Say the data is synthetic and Apache-2.0, and name the generator and seed.
4. Do not merge dev or test rows into training, and do not tune on test labels.
5. Re-run the generator with `--check` before publishing a regenerated copy.

## Limits

The corpus tests closed-book reading of short JSON records. It does not test open-domain retrieval, long
documents, multi-turn tool use, multilingual text or safety behavior. The audit proves the labels follow
the generator rules; it does not prove a model learned them. No model quality number is part of this
contract.
