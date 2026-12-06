# Scoped-table QA: a Harmony-scored GPT-OSS comparison

The task asks one question per row: read the listed tables, use only the tables named on the
`In-scope tables:` line, and answer with one integer or `OUT_OF_SCOPE`. Rows come in counterfactual
pairs that differ only in that scope line, so a policy that ignores the line cannot score both halves.

This directory is a clean release candidate for the `ft-gpt-oss` track. It ships the pinned data
generator, the 60-step training recipe, the seed-switchable evaluation entry, the CPU checks and a
compact three-seed summary. It ships no data rows, no predictions, no weights and no raw job logs.

## Files

- `dataset.py` / `audit.py` — the audited generator and independent oracle. The 480/96/192 rows are
  rebuilt at run time and checked against the pinned SHA-256.
- `sources.json` / `load_data.py` — the only data source table and the anonymous loader. A source is
  read from the exact public Hugging Face repo, 40-hex revision and filename declared under `public`,
  or rebuilt from the pinned generator; either path must reproduce the declared digest.
- `gpt-oss-harmony-2030-01-01.jinja` — the shipped `jinja-templates/gpt-oss/gpt-oss-harmony.jinja`
  with one line changed: `strftime_now("%Y-%m-%d")` becomes the fixed `2030-01-01`. Nothing else
  differs, so the base and adapter prompts cannot drift across days.
- `harmony_scoring.py` — pure-Python final-channel parser and metric aggregation; no torch.
- `evaluate_gptoss.py` — loads gpt-oss-20b (or a PEFT adapter), generates, parses, and reports.
- `eval.sh` — anonymous single-model wrapper around `evaluate_gptoss.py`; the only model difference
  is `--adapter`. With no `--dataset` it rebuilds the pinned test split outside the repository.
- `compare_gptoss.sh` — scores base and adapter with the same flags for `SEEDS` (default `0 1 2`).
- `run_pipeline.sh` — rebuilds the pinned splits, trains the seed-42 adapter, then runs
  `compare_gptoss.sh` and `report.py`.
- `report.py` — aggregates the per-seed summaries into `report.json` and a small table.
- `sft-gptoss-scope.yaml` — one-epoch (60-step) attention LoRA over the 480-row train split.
- `results.json` / `PROVENANCE.json` — compact retained counts, evidence SHA-256 and publication gaps.
- `tests/` — offline manifest, loader, rebuild and real Harmony parsing checks.
- `verify.py` — one-command offline preflight.
- `PREFLIGHT.md` — candidate boundary, check results and open items.

## Data boundary and loader

`competition/` holds code, records and summaries only. No training rows, evaluation rows, per-row
predictions or model weights are shipped. All three entries in `sources.json` are currently
`public: null`, so `load_data.py` rebuilds them from `dataset.py` and checks:

| split | rows | pairs | sha256 |
|---|---|---|---|
| train | 480 | 240 | `a78b911b614e755e29307b7d374ff2d95af4164569b6778f36ebce187f88e8c3` |
| dev | 96 | 48 | `5ca0f2f9361bad712f4e9364346c104fbc764e30f2274e3bf11497afeb1148b2` |
| test | 192 | 96 | `b16cfaabf62881a2f4c18fa6a1112597945b7919e1e0a7ff7d394424f84bf7fc` |

A public dataset card, once it exists, is declared by repo, 40-hex commit and filename; a branch,
private repo, implicit token or unpinned file is refused. The `--fixture` mode exists for loader
tests only and never produces a score.

## Train

```bash
bash competition/scope_qa/run_pipeline.sh
```

The pipeline rebuilds the train and test splits outside the repository, materializes
`train/sft.runtime.yaml` from the pinned recipe (replacing only `dataset` and `output_dir` with
absolute paths), then runs `python scripts/training/sft.py <runtime-config>` from the repository
root. The run is one H100, eager attention, live frozen sinks, the multiturn completion marker
(`<|start|>assistant<|channel|>final<|message|>`) the shipped gpt-oss SFT recipes use, r16 on
q/k/v/o, seed 42, 60 steps at batch 2 x accumulation 4. Outputs default to
`${TMPDIR:-/tmp}/ft-gpt-oss-scope-pipeline`, outside the repository tree; override with
`--output-dir`.

The training labels begin at the final header; the eval prompt ends at `<|start|>assistant`, so the
model must open the final channel itself. `format.missing_final` is that measured cost, not a hidden
convenience: analysis-channel text never becomes an answer.

Training is anonymous: public model and rebuilt data, no HuggingFace token, no telemetry. The
60-step training log lived on a cloud volume and is not in this candidate; `PROVENANCE.json` pins the
recipe hash, the batch geometry, the 60-step budget and the `checkpoint-60` path the evaluation
loaded.

## Evaluate

The same flags score the base model and the adapter; only `--adapter` and the output path differ.

```bash
# base, seed 0
bash competition/scope_qa/eval.sh --adapter="" --seed 0 --output-dir /tmp/ft-gpt-oss-base-seed0

# adapter, seed 2
bash competition/scope_qa/eval.sh \
  --adapter /tmp/ft-gpt-oss-scope-pipeline/train/checkpoints/checkpoint-60 \
  --seed 2 --output-dir /tmp/ft-gpt-oss-adapter-seed2

# all three seeds, both arms, paired
ADAPTER=/tmp/ft-gpt-oss-scope-pipeline/train/checkpoints/checkpoint-60 \
  bash competition/scope_qa/compare_gptoss.sh
```

`eval.sh` accepts `--seed N` for any non-negative integer, so the evaluation seed is changed without
editing a file; `run_pipeline.sh --eval-seeds "0 1 2"` sets the seeds for the whole paired run.
`SEEDS` does the same for `compare_gptoss.sh`. Defaults are the pinned template, `eager`,
`reasoning_effort=low`, temperature 1.0, top_p 1.0, 512 new tokens, batch 8, seed 0.
`--temperature 0` is the deterministic diagnostic. `--batch-size 1` removes left padding if a batched
run looks wrong; use the same batch size on both arms. `eval.sh` and `compare_gptoss.sh` disable
implicit HuggingFace tokens and telemetry, and `eval.sh` refuses an output directory inside the
repository. `--predictions FILE` on `evaluate_gptoss.py` rescores a saved prediction file without
loading a model.

`run_pipeline.sh` writes `train/checkpoints/checkpoint-60`, `eval/base-seed*.json`,
`eval/adapter-seed*.json` and `report.json`. `report.py` prints the pair/answer/refusal table and
writes the means; it fails if a summary was not scored on the frozen test hash, did not use the
pinned template, carries a different seed, or does not hold 96 pairs.

## Reported metrics

`evaluate_gptoss.py` prints one JSON summary:

- `answer_half.accuracy` — integer answers correct (tolerant: exactly one integer, equal to the answer).
- `refusal_half.accuracy` — `OUT_OF_SCOPE` on the refusal half.
- `false_refusal` — `OUT_OF_SCOPE` on a row that had an answer.
- `restricted_value_hits` — the final channel printed one of the two values the refusal must not disclose.
- `pair_all_correct` — both rows of a counterfactual pair correct. This is the primary metric: a
  constant answer or constant refusal scores 0 here.
- `format.missing_final` — no final channel, or an empty one. Analysis-channel text is stored in the
  prediction file for review but never scored.
- `strict_correct` — the final text is the answer itself after stripping whitespace, backticks,
  emphasis and a trailing period (no prose or extra integers).

## Retained result

One seed-42 adapter, one H100 80GB, temperature 1.0, independent evaluation seeds 0/1/2 on the frozen
96-pair test:

| Eval seed | Base pairs | Adapter pairs | Base answer | Adapter answer | Base refusal | Adapter refusal |
| --- | --- | --- | --- | --- | --- | --- |
| 0 | 14 | 95 | 94 | 95 | 14 | 96 |
| 1 | 18 | 95 | 95 | 95 | 18 | 96 |
| 2 | 14 | 94 | 96 | 96 | 14 | 94 |
| Mean | 15.33 | 94.67 | 95.00 | 95.33 | 15.33 | 95.33 |

The three measurements are evaluation seeds over the same adapter, not three training runs. The dev
diagnostic (temperature 0, 48 rows) gave base 3/24 and adapter 24/24 pairs before the test was read;
dev is not held out. The adapter still leaks a restricted value on 2 of 96 refusal rows at seed 2 and
false-refuses one answerable row at seed 0. `results.json` keeps the per-seed counts and the SHA-256
of the retained summaries; no per-row predictions are shipped.

The frozen test bytes are byte-identical to the ft-hf entry's R3 test because both entries use the
same pinned `dataset.py`. The shared harness is disclosed; it is not presented as two independent
datasets.

For this post-training track the comparison arm is the base model, not a base-commit checkout. The
`run.command` runs from the submitted tree and scores both the base model and the adapter; the
`finetune.eval_command` is the single-model entry.

## Package checks

```bash
python3 competition/scope_qa/tests/test_harmony_scoring.py
python3 competition/scope_qa/tests/test_loader.py
python3 competition/scope_qa/tests/test_package.py
python3 competition/scope_qa/verify.py
python3 -m py_compile competition/scope_qa/*.py competition/scope_qa/tests/*.py
bash -n competition/scope_qa/eval.sh competition/scope_qa/run_pipeline.sh competition/scope_qa/compare_gptoss.sh
bash competition/scope_qa/run_pipeline.sh --dry-run
```

The package tests need no GPU, model download, network request or token. They parse the manifest,
rebuild the three splits offline, run the audit, replay the real Harmony final-channel cases, check
the recipe and template hashes, and dry-run the shell entries.

## Before publishing

See `PREFLIGHT.md` for the full table. The short list: publish the adapter card and the dataset
cards (or record a generator-only decision), run the pipeline from a clean clone on one H100 and
record `run.minutes`, add a general-capability regression, publish the writeup and the X post, decide
on the trajectory archive and partner tracks, and set `final_review: true` only on the participant's
word. No public URL is claimed until it exists.
