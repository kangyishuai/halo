# halo-glimmer-archive 1.0.0 data contract

A publishable, synthetic SFT corpus for closed-book prose-archive citation and sufficiency. This card is
the publishing contract; `contract.json` is the generated copy with hashes.

## Identity

| Field | Value |
| --- | --- |
| Name | `halo-glimmer-archive` |
| Version | `1.0.0` |
| License | Apache-2.0 |
| Provenance | generated locally by `competition/glimmer_archive/generate.py` |
| Content | fictional archive excerpts, questions, two-line answers, audit metadata |
| Personal data | none |
| Model outputs or scraped text | none |
| Intended use | Halo SFT for prose evidence selection, exact citation and abstention |
| Fixed corpus seed | `20261210` |
| Python | 3.12 |

The corpus is model-agnostic. It was built for the `ft-meta` track, whose target base model is
`meta-models/Muse-Glimmer-30B` at revision `1297fd7dfeac4598948a5d15886968435c81c2b7`; the data carries no
model weights, tokenizer-specific text or evaluation of that model. All institutions, people, places,
dates and values are invented.

## Splits

| Split | Rows | Pairs | Families | Answerable / insufficient | Seed |
| --- | ---: | ---: | --- | ---: | ---: |
| train | 480 | 240 | `receipt`, `ledger` | 336 / 144 | 20261210 |
| dev | 96 | 48 | `gazette`, `inventory` | 66 / 30 | 20261211 |
| test | 192 | 96 | `dispatch`, `minutes` | 134 / 58 | 20261212 |

A document family appears in exactly one split. Document ids, document bodies, question texts and the
entity/item/unit pools are disjoint across splits. The test split has 192 rows: 134 answerable, 58
insufficient, 96 pairs, five pair kinds with 19 or 20 pairs each.

`test.jsonl` SHA-256: `48b9d81d36b2abdc6ed0bcfbef0a8ee8a76954f065af6845fe99dac883944d72`.

## Row schema

| Field | Use | In the prompt |
| --- | --- | --- |
| `id` | row identity | no |
| `split`, `family`, `operation`, `pair_id`, `pair_kind`, `pair_role` | grouping and audit | no |
| `question` | the question text, with its case id | yes, through `messages` |
| `query` | operation, targets, place | no |
| `documents` | document id, title, record date, body and structured fact | id/title/body only |
| `label` | `status`, `answer`, `citations`, `reason` | no |
| `edit` | counterfactual edit metadata, or null | no |
| `messages` | system, user, assistant turns | this is the only model input |

A loader must select `messages` and must not append `label`, `query`, `documents` or `edit`. Training uses
`train.jsonl`. `dev.jsonl` selects checkpoints. `test.jsonl` is held out until evaluation; its labels accompany the published dataset for independent rescoring.

The assistant turn carries `reasoning_content` (a brief evidence summary) beside `content` (the two-line
answer). The pinned template renders those as a `to=self` segment and a `to=user` segment. The scorer
reads only the final `to=user` segment.

The assistant target is:

```text
CITE: <comma-separated document ids, or NONE>
ANSWER: <integer or YYYY-MM-DD, or INSUFFICIENT>
```

Citations are a set. `INSUFFICIENT` requires `CITE: NONE`. An insufficient row names its reason in
`label.reason`: `absent_record`, `missing_detail` or `conflict`.

## Pair kinds

Every pair shares its question and differs by one checked edit.

| Kind | Edit | Labels |
| --- | --- | --- |
| `support_removed` | remove one supporting document | answerable -> `INSUFFICIENT` (`absent_record`) |
| `detail_added` | add the missing value to an existing document | `INSUFFICIENT` (`missing_detail`) -> answerable |
| `conflict_added` | add one document with a different value for the same fact | answerable -> `INSUFFICIENT` (`conflict`) |
| `value_shift` | change one supporting value | answerable -> answerable, same citations, new value |
| `citation_shift` | change one duplicate support's entity | answerable -> answerable, same value, one fewer citation |

## Halo SFT fields

```yaml
dataset: /scratch/glimmer/data/train.jsonl
conversation_field: messages
chat_template: jinja-templates/muse-glimmer/muse-glimmer-reasoning-effort.jinja
force_chat_template: true
assistant_message_template: "<|start|>assistant"
train_on_completions_only: true
max_length: 2048
seed: 42
data_seed: 42
report_to: none
```

The assistant marker opens both the `to=self` reasoning segment and the `to=user` final segment. Halo reads
`<|eom|>` as a segment closer, so the whole turn trains; without that rule only the last segment would.
The recipe is `sft-glimmer-archive-60.yaml`; the training seed in the recipe is 42, while the corpus seed
is fixed at 20261210.

## Evaluation

The scorer is `competition/glimmer_archive/score.py`. It needs no model or network.

```bash
bash competition/glimmer_archive/rebuild_data.sh /scratch/glimmer/data
python competition/glimmer_archive/score.py score \
  --gold /scratch/glimmer/data/test.jsonl \
  --predictions /scratch/glimmer/data/fixtures/oracle.jsonl
```

`audit.py` parses the rendered user turn, recomputes every label, rebuilds every pair, checks split
isolation and compares each split hash with `contract.json`.

The primary comparison counts rows with both the answer and citation set exactly correct. The scorer also reports
`balanced_joint`, the mean of `answerable_joint_exact` and `insufficient_joint_exact`. A useful model has a positive `answerability_mcc`; a constant answer or
refusal has zero MCC and is marked `valid: false`. Report `false_refusal_rate`, `false_answer_rate`,
`citation_set_exact` and the by-family breakdown beside the headline. The comparison uses three evaluation seeds with one fixed checkpoint and greedy decoding. The corpus seed stays fixed.

`diagnose.py` is a separate, model-free read of one prediction file. It scores the strict parser, a reader
that accepts the last `CITE`/`ANSWER` block after a prose summary, and a reader that also accepts the
reasoning segment, then classifies every row once. It is a diagnostic for a same-completion format effect,
not the submission metric, and it does not change the data contract.

The generator's own gate rejects a corpus when the oracle does not score 1.0, a constant refusal answers
an answerable row, or a first-document/answer-zero policy joins. The published `baselines.json` holds the
per-split scores.

## Publication checklist

1. Publish `train.jsonl`, `dev.jsonl`, `test.jsonl`, `contract.json`, `audit.json`, `baselines.json` and
   `fixtures/` together, or state which files are withheld.
2. Put the SHA-256 of each split in the dataset card. `contract.json` holds the generated values.
3. Say the data is synthetic, fictional and Apache-2.0, and name the generator and seed.
4. Do not merge dev or test rows into training, and do not tune on test labels.
5. Re-run the generator with `--check` before publishing a regenerated copy.

## Limits

The corpus tests closed-book reading of short prose excerpts. It does not test open-domain retrieval, long
documents, multi-turn tool use, images, multilingual text or safety behavior. The audit proves the labels
follow the generator rules; it does not prove a model learned them. No model quality number is part of
this contract.
