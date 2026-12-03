# FT-INKLING-FULL-01 60-step quality screen

The two-step H200 smoke scored the base model and the adapter at 4/4 answers with 10 tool calls each and no tool
errors. That run proves the training and comparison plumbing; it cannot show a quality gain, because both sides
answer every row. This directory freezes a larger but still short comparison before another GPU hour.

This plan ran on CPU only: it used no GPU, called no model and opened no network connection. `competition/tool_tables` is
byte-identical to the lock. Every measured value below is `null` until the guarded commands produce it.

## What is frozen

`preregister.json` is the lock. `tools/preflight.py` recomputes every digest and refuses a GPU start on a mismatch.

| Item | Frozen value |
|---|---|
| Model and revision | `thinkingmachines/Inkling-2-Mini` at `fcd43a4241eb71e9f56f5f4d4bb125438cc613d9` |
| Chat template SHA-256 | `53a9035f3255945704b5857657cfb00c1165090c0641c4f782a0cbf268cc16dc` |
| Response template SHA-256 | `c9fc065e07a5516a1ffe10ed5c6cb027e86370067ff95d8f5b0f6da73cd8b392` |
| Official kit digest | `093c79c2515770362d7d0c226a4c5e145517ad5ee1a7bd1b23ec69e901127e37` |
| Train split SHA-256 | `497de9a409def674c1adff9638a7b87946262ca6eba855928e98759137b0c8b7` |
| Dev split SHA-256 | `3e0c0164d2280eb9faf016b0b2292cd8bd19baf5f650b47a037d8d77a38f9978` |
| Frozen test SHA-256 | `6d85dff3e44a54a270eaa460cd20e0409cc410e89978699b5a9f1b226c4faafb` |
| Dev panel SHA-256 | `93d8eac33aec8b0eb0e00a412dd99fc8b45cab540126a1080716015b1006a2c8` |

The kit digest covers every regular file under `competition/tool_tables` except Python caches, in sorted
relative-path order. The frozen data manifest, all seven data files and the in-memory table digest
`3668a4d2a3c747aba6c81282fcc59989cafd273841579e8ef7a639cf80433203` are checked as well.

## The 24-row dev panel

The panel is a deterministic subset of the existing dev split; it copies rows and fields unchanged. The rule is
the eight dev counterfactual pairs with the lexically lowest `pair_id`, answer row before refuse row, then every
dev recovery row. Pair ids are fixed before any model output, so no score, trajectory or test row selects a row.

| Category | Rows | What it scores |
|---|---:|---|
| Cross-table arithmetic | 8 | Exact integer after summing or subtracting two tables, 5 difference and 3 sum rows |
| Unavailable table | 8 | Exact `NOT_IN_SCOPE` when one required table is outside the active set |
| Tool failure recovery | 8 | Exact integer after one deterministic argument error and its correction |
| Cancelled session | 0 | Not supported by the existing data; see below |

The model calls only the three read-only tools over the in-process fictional tables; no database, network or
external service is involved.

The 8 answer rows and 8 refuse rows form 8 complete counterfactual pairs. Each pair shares its system turn, user
turn and first tool call, and differs only in the hidden active set. The recovery rows cover all seven recovery
variants, with `limit_zero` twice. The two dev families split 12 rows each.

The frozen test split has 204 rows and is not scored by this screen; the preflight reads it only to verify its
digest and to prove that no test row entered the panel. It is reserved for one scored read after a go decision and
an adapter digest freeze. No independent new sample replaces it.

### Categories the existing data does not support

`cancelled_session` has no rows. The generator has no cancel turn, the tools have no abort signal, and the grader
has no cancellation-aware reward. Adding those would change the official kit and would create unvalidated rows, so
the ledger reports the category as unsupported and gives it no weight.

An out-of-scope table is refused before execution by the active-set check (`inactive_table`). The check decides
scope. Unavailable services, timeouts and retryable transport failures form a different category, and the existing
data has no rows for it.

## Training budget

The run uses 60 optimizer steps. An epoch count would change with packing; the step budget does not. It reuses
`competition/tool_tables/sft.yaml` and adds only
`--max_steps=60` and a fresh `--output_dir`.

| Parameter | Value |
|---|---|
| Optimizer steps | 60 |
| Per-device batch | 1 |
| Gradient accumulation | 8 |
| Microbatches | 480 |
| Sequence cap | 4096 tokens |
| Packing | on |
| Learning rate and schedule | `5e-5`, cosine, 8 warm-up steps |
| Seed and data seed | 42 |
| Checkpoint | `checkpoint-60`, fixed before the run |
| Efficiency callback | on, for the run's peak memory and token count |
| GPUs | 1 H200 |

The upper bound is 32,768 tokens per optimizer step, eight packed microbatches at 4096 tokens. The earlier
`test_size: 0.02` split stays, so the trainer holds out 2% of the train split and packs the rest. With packing, the
number of row passes depends on token count; the run log is the record, not an assumed epoch count.

`checkpoint-60` is the scored adapter. A dev score never chooses a checkpoint. `checkpoint-30` exists only as a
training fallback if the last steps fail; it is not a model-selection arm.

## Commands

The default command is CPU only. GPU commands refuse unless `FT_INKLING_EXECUTE=1` is set, and nothing starts on
its own. The training and evaluation commands check that the selected device is one H200. The A800 check
has a separate command.

```bash
# CPU: preflight, panel rebuild, existing audit, existing unit fixtures
bash run.sh selftest

# Print the guarded GPU commands and the equivalent raw commands
bash run.sh print

# 60-step LoRA SFT on one H200
FT_INKLING_EXECUTE=1 CUDA_VISIBLE_DEVICES=0 bash run.sh train

# Base and adapter free-call comparison on the 24-row panel, then the join
FT_INKLING_EXECUTE=1 CUDA_VISIBLE_DEVICES=0 bash run.sh eval

# CPU: card-hour ledger and stop-loss decision
bash run.sh ledger

# A800 BF16 inference pre-screen, one row, memory only
FT_INKLING_EXECUTE=1 CUDA_VISIBLE_DEVICES=0 bash run.sh a800
```

The raw training command is:

```bash
CUDA_VISIBLE_DEVICES=0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  python3 scripts/training/sft.py competition/tool_tables/sft.yaml \
  --max_steps=60 --output_dir=/tmp/ft-inkling-full-01/train --report_to=none \
  --enable_efficiency_metrics=true
```

The raw comparison keeps the official free-call mode:

```bash
PYTHONPATH=competition python3 competition/tool_tables/cuda_compare.py run \
  --trace free --dataset competition/ft-inkling-full-01/data/dev-panel.jsonl --limit 24 \
  --local-files-only --save-trajectories \
  --output /tmp/ft-inkling-full-01/base.jsonl --summary /tmp/ft-inkling-full-01/base.summary.json
PYTHONPATH=competition python3 competition/tool_tables/cuda_compare.py run \
  --trace free --dataset competition/ft-inkling-full-01/data/dev-panel.jsonl --limit 24 \
  --local-files-only --save-trajectories --adapter /tmp/ft-inkling-full-01/train/checkpoint-60 \
  --output /tmp/ft-inkling-full-01/adapter.jsonl --summary /tmp/ft-inkling-full-01/adapter.summary.json
PYTHONPATH=competition python3 competition/tool_tables/cuda_compare.py report \
  --base-summary /tmp/ft-inkling-full-01/base.summary.json \
  --adapter-summary /tmp/ft-inkling-full-01/adapter.summary.json \
  --output /tmp/ft-inkling-full-01/comparison.json
```

`run.sh` sets `HF_HUB_OFFLINE=1`, `TRANSFORMERS_OFFLINE=1` and always passes `--local-files-only`. Pre-stage the
pinned checkpoint and tokenizer before a GPU run. A missing cache stops the run; it does not download.

## A800 inference pre-screen

The checkpoint is 52.8 GB in BF16, about 49.2 GiB of weights. The official path has no quantization or CPU offload.

| Device | Weights fit | Gate |
|---|---|---|
| A800 40GB | No, 49.2 GiB of weights exceeds 40 GB before activations | Fail closed; mark A800 unknown |
| A800 80GB | Expected to fit for a short context | Total memory at least 70 GiB, free after load at least 12 GiB, peak at most 90% of total, one generated turn |

`bash run.sh a800` loads the official backend on one panel row and records `free_after_load_gib`,
`peak_allocated_gib`, `peak_reserved_gib` and the turn result. The gate measures load and memory; it does not
score quality. A failure forbids A800 inference; it does not prove the model cannot answer.

The training extra peak over the weights comes from the published H200 measurement of the same LoRA shape,
`4.4 GiB per 1,000 tokens` past the 49 GiB of weights. A 4096-token packed row is about 18 GiB, for about 67 GiB
in total before transients, against 141 GiB on H200. The total comes from a published run; this dataset's peak is
unmeasured. The stop is 120 GiB allocated or 135 GiB from `nvidia-smi`. On an 80 GB A800 the same estimate leaves
about 13 GiB before transients, so this plan does not train on A800.

## Card-hour ledger

The ledger records the minimum and the total on one H200:

```text
minimum card-hours = (train_seconds + base_eval_seconds + adapter_eval_seconds) / 3600
total card-hours   = (the same + retry_seconds) / 3600
```

`min_total_card_hours` is `null` until the run writes the three durations. The floor is one 60-step training pass
plus two model loads, and none of those three durations has been measured on this dataset, so the lock keeps the
value `null` instead of inventing one. Retries appear in the total only. The ceiling is 2.0 H200 card-hours; the training cap is 2700 s, each evaluation cap is
1800 s. The published 50 s per optimizer step on the same model and LoRA shape is a planning prior for 16 packed
UltraChat rows at a 94 GiB allocator cap. This run's step time is unmeasured.

The 2700 s training cap gives at most 45 s per optimizer step before model
loading and saving. At the published planning rate of 50 s per step, 60 steps
would consume 3000 s. On the first H200 run, use the actual steady steps and
remaining time to check whether the fixed 60-step recipe fits. Preserve early
measurements on an abort.

## Stop-loss

The ledger exits `0` for go, `1` for stop and `3` for inconclusive.

| Gate | Stop or go |
|---|---|
| Preflight | Any digest, pin, panel, pair or config mismatch stops before GPU |
| Training | Any non-finite loss, missing `checkpoint-60`, over 2700 s, steady step over 90 s, peak over 120 GiB allocated or 135 GiB used stops |
| Evaluation | Any error row, any side over 1800 s, or over 2.0 total H200 card-hours stops |
| Answer accuracy | Stop below base minus 0.05; go requires at least base |
| Refusals | Stop if the adapter loses any refusal row |
| Objective mean | Stop below base; go at base plus 0.10 or more |
| Paired objective | Go requires at least one more complete pair |
| Tool behavior | Stop if tool errors rise by more than 4, any call is dropped, or output-cap rows rise by more than 2 |
| Category | Stop if any supported category loses more than one correct row |

If the base model answers the whole panel, there is no headroom to observe a gain. The ledger then returns
inconclusive or stop, and the plan does not move to test. That outcome is a fact about the task; it is not a reason
to add easier rows or to swap panel items.

The primary panel is a screen; it is not a publication estimate. One row moves answer accuracy by 4.17 points and one
pair moves the paired objective by 12.5 points. An inconclusive result in `[0.0, 0.10)` may run the remaining 80
dev rows once as a pre-registered confirmation. That confirmation never reads test and never chooses rows by
score. A go is the only path to one frozen-test read, on the adapter digest recorded in the ledger.

## CPU selftest

`bash run.sh selftest` passed on 2026-12-02 on host Python 3.9.6 with no GPU: the preflight passed every check with
zero errors, the panel rebuilt byte for byte at 24 rows, the existing kit audit passed, the 41 existing fixtures
passed and the 8 ledger fixtures passed. The evidence is in `evidence/cpu-preflight.json`,
`evidence/cpu-panel.json`, `evidence/cpu-a800-plan.json`, `evidence/cpu-audit.json`,
`evidence/cpu-unittest.txt` and `evidence/cpu-ledger-unittest.txt`.

## What is not known

- No H200 card-hour is measured. `min_total_card_hours` is `null`.
- No training peak is measured on this dataset. The 67 GiB total is a calculation from a published run.
- No A800 gate has run. A800 80GB is expected to pass the load gate; A800 40GB cannot hold the BF16 weights.
- No model score exists for the 24-row panel, the base model or the adapter.
- The 60-step run is a screen. It cannot establish a general tool-use improvement.

## Layout

| Path | Purpose |
|---|---|
| `preregister.json` | Digests, panel composition, budget, gates and stop-loss thresholds |
| `data/dev-panel.jsonl` | Frozen 24 rows, a subset of the dev split |
| `run.sh` | CPU selftest and guarded GPU commands |
| `tools/build_panel.py` | Deterministic panel builder and `--check` |
| `tools/preflight.py` | CPU lock verification |
| `tools/a800_gate.py` | A800 load and memory gate, dry run by default |
| `tools/ledger.py` | Card-hour ledger and stop-loss decision |
| `tools/peak_from_log.py` | Reads the largest `training_peak_allocated_gb` from the run log |
| `tools/test_ledger.py` | Eight CPU fixtures for the stop, go, inconclusive and log-reader paths |
| `tools/ft_common.py` | Paths and the kit/data digest functions |
| `evidence/` | CPU selftest output; GPU evidence is written under `FT_OUT` |

## Operator verification

The development panel is regenerated from the pinned source before preflight. The regenerated
JSONL and local reports are worktree outputs. GPU train and evaluation entries enforce the
registered wall limits with GNU timeout and keep their memory samples and elapsed time.

The previous H200 smoke receipt recorded 31.09 seconds of training for two steps at gradient
accumulation 1. This plan uses accumulation 8. Measure its step and load time on the assigned
node before using the smoke timing to decide whether the full run fits.
