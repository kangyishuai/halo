# Single-H200 evidence-QA runbook

This page documents the `ft-nemotron` evidence-QA training and evaluation
commands. The 60-step checkpoint and its three H200 evaluation runs are
recorded in the [H200 receipt](../results/ft-nemotron/h200-evidence.json).

## Pinned inputs

| Item | Value |
| --- | --- |
| Base model | `nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16` |
| Revision | `a9904d24bcc1d289a1950fa9d2b978c47cf903b9` |
| Corpus | `competition/evidence_qa/generate.py`, seed `20261210`, splits 480/96/192 |
| Split use | Train on `train.jsonl`; evaluate on the fixed `test.jsonl` |
| Recipe | `competition/evidence_qa/sft/nemotron-3.5-lightning-evidence-qa-60.yaml` |
| Evaluation | `competition/evidence_qa/evaluate.py` |

The corpus is reproducible with Python 3.12. `generate.py --check` compares a generated or downloaded dataset with
a fresh generation and fails on any difference. `dev.jsonl` is held out for checkpoint selection; this
pilot trains 60 steps and evaluates the final `checkpoint-60`, so it does not use dev to pick a step.

```bash
python competition/evidence_qa/generate.py --out-dir "$DATA_DIR"
python competition/evidence_qa/audit.py --data-dir "$DATA_DIR"
```

## Fixed backend: Halo's native `nemotron_h`, not a stock reload

Both arms load through `halo.model_loading.model_preparation.auto_load_model` after
`apply_family_patches`, which applies `apply_nemotron_h_patches` before the model is constructed.
That patch rewrites the mixer to take `config.time_step_limit` and the Mamba scan per group and per
document. Lightning declares no `time_step_limit`, so the class default `(0, inf)` applies.

Stock transformers instead clamps the time step at `time_step_min` (`0.001`). The family page measures
the two floors apart: upstream's floor reads 0.05 to 0.09 nats higher on Super VL from 8k to 50k
tokens, and 0.11 higher on Lightning at 8k
([Mamba layers](../../agent-docs/models/nemotron-h.md#mamba-layers); the cookbook repeats the warning
for a stock reload,
[Export and serve](../../human-docs/cookbooks/halo-nemotron-3.5-super-cookbook.md#export-and-serve)).
A comparison that put one arm on Halo's `(0, inf)` path and the other on a stock
`AutoModelForCausalLM.from_pretrained` reload would mix a known output shift with the adapter and
attribute it to training. This evaluation never does that:

- Both arms use transformers' native `nemotron_h` class with `trust_remote_code=False`, the family
  patches already applied, and Halo's `finalize_loaded_model`. The loader pins
  `time_step_limit` to `(0, inf)`, refuses a checkpoint that declares another floor, and verifies every
  loaded mixer carries it, so a future config cannot silently reintroduce the stock clamp on one arm.
- The adapter arm applies the saved PEFT adapter to a fresh load of the same base with
  `load_base_for_adapter` and `apply_adapter`; the base arm loads the same base through the same
  function. The adapter is not merged into a second checkpoint, and no arm is served by vLLM or
  SGLang.
- Attention is pinned to `sdpa` for both arms. SDPA runs on H200 and on every other CUDA GPU (and on
  CPU), so the command is not tied to one host, and both arms use the same kernel. On Hopper the
  load's cuDNN SDPA guard takes cuDNN off for both arms. Training on H200 may auto-select FA3; that is
  the training kernel, not a second evaluation backend. The eval is an inference comparison under one
  fixed backend, not a training-vs-eval backend comparison.
- `--attn-implementation` can be set to another backend, but then both arms take it and the run needs
  a host where it imports. The default stays `sdpa` so the same command reruns off H200.

The time-step limit is the reason not to use a stock reload as a shortcut: a stock reload is a
different model implementation, even when the weights and adapter are the same.

## Sixty-step SFT on one H200

The recipe mirrors the settings of the two-step H200 smoke where that run has evidence: native
`nemotron_h`, LoRA `r=16`, `alpha=32` on attention and Mamba projections, no expert adapters,
`moe_balancing: none`, `packing: false`, `max_length: 2048`, one prompt per micro-batch, and a
`checkpoint-60` adapter save. It adds gradient accumulation 4, so 60 optimizer steps see 240 of the
480 train rows.

```bash
bash competition/evidence_qa/reproduce.sh train \
  --output_dir=/mnt/<verified-scratch>/nemotron-evidence-qa-60
```

The recipe's default `output_dir` is `/tmp`; override it to a verified large volume. Before launching,
check free GPU memory and the target filesystem: the bf16 release is about 63 GB of weights, and the
run keeps LoRA state and 2,048-token activations beside it. H200 141 GB is the intended card. The
two-step smoke proved this model, these targets and the adapter save path on one H200; it does not
prove the 60-step run's memory, time or quality.

The run saves under `<output_dir>/checkpoint-60/`. With `save_only_model: true` and PEFT, expect
`adapter_config.json` and an adapter weight file there, not a full model.

## One command for both arms

The command always runs the base and the adapter. There is no separate base command and no adapter
merge step.

```bash
python competition/evidence_qa/evaluate.py \
  --data "$DATA_DIR" \
  --adapter /mnt/<verified-scratch>/nemotron-evidence-qa-60/checkpoint-60 \
  --output /mnt/<verified-scratch>/evidence-qa-eval
```

The model and revision default to the pinned values above. Pass `--model` and `--revision` only when
the adapter's `base_model_name_or_path` names that same checkpoint, such as a local copy the adapter
was trained from; `--plan` refuses an adapter that names another base or, when the adapter config records one, another
revision. `--output` receives:

| File | Contents |
| --- | --- |
| `base.predictions.jsonl` | one response per test row, with the encoded-input SHA-256 |
| `base.score.json` | the full scorer report for the base |
| `adapter.predictions.jsonl` | the same rows for the base plus adapter |
| `adapter.score.json` | the full scorer report for the adapter |
| `comparison.json` | metric deltas, quality gates, per-family deltas, transitions, changed rows, fix counts |
| `resume/` | optional journal: pinned identity and immutable per-arm batches |

`comparison.json` must show `same_prompts: true` and `arm_differences: []`. The command raises if
either fails: a changed prompt or a second arm setting means the comparison is not base-vs-adapter.
Both arms use the same tokenizer, dtype, attention backend, seed, greedy decoding, `--max-length` and
`--max-new-tokens`. A prompt over `--max-length` raises instead of being truncated, so both arms see
the whole row.

`value_fixes` counts answerable rows whose value became correct; `citation_fixes` counts rows whose
citation set became correct. `changed_rows` lists the exact answer and citation changes, so a value
gain cannot hide a citation loss, and the reverse. `balanced_joint` is the headline; read
`answer_value_accuracy`, `citation_set_exact`, `false_refusal_rate` and the by-family deltas beside it.

Check the plan on CPU before spending a GPU:

```bash
python competition/evidence_qa/evaluate.py \
  --data "$DATA_DIR" \
  --adapter /mnt/<verified-scratch>/nemotron-evidence-qa-60/checkpoint-60 \
  --plan
```

`--plan` validates the split, labels and adapter config and prints both arm settings without importing
torch. `--limit N` scores only the first N rows and marks `full_split: false`; it is a smoke check, not
a result.

## Preemption and exact resume

A 15-minute model load followed by a preemption throws away every response held in process memory. Add
`--save-every N` to write an immutable batch every N rows; after a restart, run the same command with
`--resume` and the same `--output`. `--resume` starts each arm at the first row the journal does not
hold, reuses a completed arm, and refuses a changed split, row order, model revision, adapter, decoding
setting, template or device. It also refuses a truncated, duplicated, gap or overlapping batch and a
row written for the other arm. Raw prediction files are verified and never silently overwritten.

The journal lives under `<output>/resume/`. `RESUME.md` has the layout, the identity fields, the
`--plan --resume` check, and the contract the outer Modal wrapper must follow: commit the volume after
each `resume/<arm>/batch-*.jsonl`, not only at the end, because a preemption does not run `finally`.
Start a fresh `--output` when the identity changed or when an older run has no journal; the stopped
`test-final-answer` run predates the journal and cannot resume its first 16 base rows.

## Off H200

`sdpa` and bf16 are the portable path. A host needs room for the 63 GB bf16 weights plus generation
workspace; H200 141 GB is the target, an 80 GB card is not measured, and CPU is not practical at this
size. The command loads one arm at a time and frees it before loading the other, so host RAM must hold
one copy, not two. If a Mamba generation cache fails on a host, `--no-cache` changes only speed and
memory, not the prompt or the comparison; report which flag produced a result.

## First-run checks

1. Run `--plan`; `arm_differences` must be empty and the adapter config must name the pinned base.
2. Run the generator's `--check` and the audit; the committed test split has 192 rows and its labels
   score 1.0 with the oracle.
3. Confirm `checkpoint-60/adapter_config.json` and its `adapter_model.*` weight file exist, and that
   `base_model_name_or_path` is the pinned release.
4. After evaluation, read `same_prompts`, `arm_differences`, `changed_row_count`, `value_fixes` and
   `citation_fixes` before reading `balanced_joint`.
5. Before restarting a journaled run, run `--plan --resume`; `journal.resumable` must be true and
   `next_row` must equal the end of the last committed batch. A mismatch means a fresh `--output`.
6. Spot-check a few `adapter.predictions.jsonl` responses for the two-line `CITE`/`ANSWER` shape and
   for a ` thinking` wrapper; the scorer reads the last `CITE` and `ANSWER` lines.

## Risks and limits

- The recorded evaluation uses the final `checkpoint-60`. The plan fixes it
  before evaluation, and reserves `dev.jsonl` for development checks.
- The recipe excludes expert adapters (`up_proj`/`down_proj`) so the saved adapter loads through the
  evaluation's PEFT path. Training expert adapters would need a different load/fold path; adding them
  without that path would leave part of the trained adapter unloaded.
- `moe_balancing: none` keeps the router bias buffer frozen. A balancing mode that updates it would
  make the adapter arm differ by a buffer the adapter save may not carry.
- The evaluation fixes SDPA for both arms, while the H200 training run may select FA3. That is a
  deliberate portable inference backend; it is not a comparison between two training backends.
- The test split is 192 rows. A small `balanced_joint` delta can come from a handful of rows; read the
  paired transitions and per-family deltas before calling a gain. Report the fixed corpus seed and the
  inference settings with any number.
- The data generation pins Python 3.12 because `random.Random.sample` order is part of the
  byte-for-byte contract. A 3.13 run can produce different bytes; `--check` catches it.
- CPU-only checks in this checkout cover generation, audit, parser fixtures, arm consistency and lint.
  They do not cover a GPU load, generation, or adapter application.
- The fixed-checkpoint command uses the public base revision. It accepts an
  already extracted adapter or downloads the pinned public adapter anonymously.

## Fixed-checkpoint replay from a clean checkout

Run the replay in the public Halo Hopper image. The evaluator uses the fixed
192-row split, fixed base revision, BF16 SDPA and greedy decoding. It checks
the adapter configuration and weights before applying them.

```bash
SEED=20261210 OUT=/tmp/nemotron-base bash competition/evidence_qa/reproduce.sh score
ADAPTER=/path/to/extracted/adapter SEED=20261210 OUT=/tmp/nemotron-adapter \
  bash competition/evidence_qa/reproduce.sh score
```

For anonymous public-adapter replay, set `ADAPTER_REPO=OWNER/NAME` and
`ADAPTER_REVISION=COMMIT_SHA` instead of `ADAPTER`. Use the actual published
repository and full adapter revision. The other fixed evaluation seeds are
20261211 and 20261212. Each run needs a fresh output directory outside the
checkout. Omitting `OUT` selects an unused temporary path.

Add `--plan` and omit `--out` to verify the pinned split and, when a local
directory is supplied, both adapter digests without downloading weights.
