# Submission

<!-- Clean preflight candidate. final_review stays false and no public URL is claimed until the
participant authorizes publication. This file says in words what submission.yaml says in fields:
keep the two in step and state no number here that the manifest does not hold. -->

## Track

- Track: ft-gpt-oss
- Model: openai/gpt-oss-20b
- Category (optimization tracks): not applicable (post-training)
- Reference row (optimization tracks): none
- Best-use tracks: none
- Team lead: @kangyishuai
- Planned public fork branch: `codex/halo-ft-gpt-oss-scope`.

## What changed and why

We LoRA-post-train `openai/gpt-oss-20b` on a synthetic table-scope QA task: the model reads several tables,
answers a lookup, difference or sum from only the tables named on the `In-scope tables:` line, and returns
`OUT_OF_SCOPE` when a required table is unselected. The 480-row training split comes from the deterministic,
audited generator in `competition/scope_qa/dataset.py`; the 192-row test split is frozen from disjoint table
and field names. It was first evaluated after training and kept fixed for the replay. Each pair keeps the tables, values and question
identical and changes only the scope line, so a constant answer or a table-name shortcut fails one side.
Training is a 60-step attention LoRA (q/k/v/o, r16) on one H100 with seed 42, eager attention and the base
model's live sinks. Evaluation is one command for the base model and the adapter, parses only the Harmony final
channel, and pins the template date so prompts cannot drift. The candidate contains no rows, predictions or
weights: `load_data.py` rebuilds each split from the pinned generator or takes an exact public Hugging Face
revision declared in `sources.json`, and refuses any other version or digest.

## Result

On the frozen 192-row test (96 counterfactual pairs), one NVIDIA H100 80GB HBM3, one seed-42 adapter,
sampling at temperature 1.0 with independent evaluation seeds 0, 1 and 2:

| Eval seed | Base pairs | Adapter pairs | Base answer | Adapter answer | Base refusal | Adapter refusal |
| --- | --- | --- | --- | --- | --- | --- |
| 0 | 14 | 95 | 94 | 95 | 14 | 96 |
| 1 | 18 | 95 | 95 | 95 | 18 | 96 |
| 2 | 14 | 94 | 96 | 96 | 14 | 94 |
| Mean | 15.33 | 94.67 | 95.00 | 95.33 | 15.33 | 95.33 |

The primary metric is `pair_all_correct`: mean 15.33 -> 94.67 of 96 pairs. The adapter's remaining errors are
small but real: eval seed 2 still leaks a restricted value on 2 of 96 refusal rows, and eval seed 0 false-refuses
one answerable row; seed 1 misses the final channel once. A deterministic 48-row dev diagnostic, run before the
test was read, gave base 3/24 and adapter 24/24 pairs; dev is not held out and is not part of the headline.

The [H100 replay receipt](scope_qa/H100-REPLAY.json) pins the adapter bytes
and all six outputs. An offline recomputation reproduced the original scores for all 1,152 predictions.

These are three evaluation seeds of the same seed-42 adapter, not three training runs. The frozen test bytes
are byte-identical to the ft-hf entry's R3 test because both entries use the same pinned `dataset.py`; this is
disclosed as a shared harness, not an independent dataset.

## How to reproduce

From the root of this branch, use one H100 in the specified Halo image. The first command repeats training. The loop scores the recorded base and published adapter separately, one seed per process.

```bash
python -B competition/reproduce.py train
for arm in base adapter; do
  for seed in 0 1 2; do
    ARM="$arm" SEED="$seed" python -B competition/reproduce.py eval || exit 1
  done
done
```

Each run prints a new output directory. To choose one, set `OUT` to a fresh absolute path outside the checkout for that invocation. Leave `ADAPTER` unset for the pinned downloads. The adapter run verifies both checkpoint files before generation.

Wall time was not measured end to end.

## What it builds on

Nothing. The base model is `openai/gpt-oss-20b` at revision
`6cee5e81ee83917806bbde320786a8fb61efebee`; the data generator, frozen split recipe, training recipe and
evaluator are in this repository.

## Limits

The test is synthetic, schema-disjoint and small (96 pairs); it measures scope-conditioned refusal and
arithmetic over listed tables, not general table reasoning. The base model already answers the answer half at
95.00 of 96 on average, so almost all of the gain is refusal-boundary calibration. Only one training seed (42)
was run, so training-seed variance is unknown. The three sampling evaluations share a fixed checkpoint and test.
The [additional diagnostics](scope_qa/LOCAL-DIAGNOSTICS.md) cover ordinary prompts on H100 and local hardware,
and new public-source table questions on local hardware. We preserved the H100 predictions privately. The adapter, training dataset, writeup
and X post are not published; those fields are blank, the full pipeline was not rerun from a clean clone in this
session, and `final_review` stays false. The frozen test bytes are shared with the ft-hf entry because both use
the same pinned generator; the shared harness is disclosed rather than presented as two independent datasets.

## Acknowledgment

- Rules read and accepted by: @kangyishuai, 2026-12-02
