# Batched saving and exact resume

A preempted GPU job loses everything held in process memory. `evaluate.py` can now write
one immutable batch of raw predictions every `N` rows, and a restarted run continues at the
first row the journal does not hold. The ordinary command, the data, the scorer, the recipe
and the comparison are unchanged; the journal is opt-in.

```bash
# first attempt: save a batch every 16 rows
python competition/evidence_qa/evaluate.py \
  --adapter /path/to/checkpoint-60 \
  --output /path/to/eval \
  --split test --no-thinking \
  --save-every 16

# after a preemption: same command, same --output, add --resume
python competition/evidence_qa/evaluate.py \
  --adapter /path/to/checkpoint-60 \
  --output /path/to/eval \
  --split test --no-thinking \
  --resume
```

`--resume` without `--save-every` continues at the default of 16 rows per batch. Do not
delete or rename the output directory between attempts.

## What the journal pins

`<output>/resume/identity.json` names one evaluation. A resume is accepted only when every
field below still matches; a difference stops the run before a model loads.

| Field | Pinned value |
| --- | --- |
| Data | the split file's SHA-256, the split name, the row count and the ordered row ids |
| Sample order | the ordered id list and its SHA-256 |
| Model | `--model` and `--revision` |
| Adapter | SHA-256 and per-file SHA-256 of every regular file under `--adapter` |
| Decoding | dtype, attention implementation, max length, max new tokens, seed, greedy settings, cache, thinking mode |
| Template | tokenizer id, `trust_remote_code` and the SHA-256 of the tokenizer's `chat_template` |
| Device | the resolved device of the run (`cuda` on the H200 job) |

The adapter path is not part of the identity: the same bytes mounted at another path still
resume. The data path is not part of it either; the split bytes and row order are.

## Files

```
<output>/resume/identity.json                     # both arms, written before the first batch
<output>/resume/base/batch-000000-000016.jsonl    # immutable, one row per line
<output>/resume/base/batch-000016-000032.jsonl
<output>/resume/base/complete.json                # written after the final base files
<output>/resume/adapter/batch-000000-000016.jsonl
<output>/resume/adapter/complete.json
<output>/base.predictions.jsonl                   # derived from the batches
<output>/base.score.json
<output>/adapter.predictions.jsonl
<output>/adapter.score.json
<output>/comparison.json
```

A batch file is the durable unit. It is written through a temporary file, fsynced, and
renamed into place, so a file whose name matches `batch-<start>-<end>.jsonl` is complete.
A `.batch-*.tmp` file is never read. A batch is never rewritten: the writer accepts an
identical existing file and refuses a different one. The final prediction files are
verified against the batches and are never silently overwritten either.

`complete.json` is a fast-skip marker. A resume still re-checks it against the batches; a
marker without every batch is refused.

## The outer Modal contract

The evaluation writes the journal inside the mounted volume; only the outer function can
commit it. `VOLUME.commit()` at the end of the function is not enough: a preemption kills
the process before `finally` runs. Commit while the evaluation runs.

The current wrapper's `image_for` uploads
`.ops-runtime/worktrees/ft-nemotron/competition/evidence_qa` to `/root/halo-evidence`.
Point that upload at this worktree's `competition/evidence_qa` (or copy `evaluate.py` and
`journal.py` into the uploaded directory) before the next attempt. Otherwise the container
still runs the old evaluator, which has no `--save-every` or `--resume`.

1. **Which files need a commit.** After each `resume/<arm>/batch-<start>-<end>.jsonl`
   appears, and after `resume/identity.json` on the first attempt. Commit the whole volume;
   the batch file is the unit that makes the progress durable. Also commit after
   `resume/<arm>/complete.json` and the final predictions. The final files are derived from
   the batches, so losing an uncommitted final file costs a rescore, not a rerun.
2. **How to commit while a subprocess runs.** Poll the subprocess and commit on a fixed
   interval. A 30-second interval bounds the lost work to the batches written since the
   last commit.

```python
import subprocess
import time

process = subprocess.Popen(command, cwd=OFFICIAL, env=env)
try:
    while process.poll() is None:
        time.sleep(30)
        VOLUME.commit()
finally:
    process.wait()
    VOLUME.commit()
if process.returncode:
    raise RuntimeError("evaluation failed; inspect the log")
```

3. **Replace the output `mkdir`.** The old wrapper used
   `out.mkdir(parents=True, exist_ok=False)`, which is what failed on the restart. Use
   `out.mkdir(parents=True, exist_ok=True)`, add `--save-every 16` on a fresh output and
   `--resume` when `out/resume/identity.json` exists. The snippet picks one; `--resume`
   alone continues at 16 rows per batch, and adding `--save-every` beside it only changes the
   size of the batches written after the restart.

```python
out.mkdir(parents=True, exist_ok=True)
resume = (out / "resume" / "identity.json").is_file()
flags = ["--resume"] if resume else ["--save-every", "16"]
```

4. **When the run is resumable.** All of these hold:
   - `<output>/resume/identity.json` is on the committed volume and matches the invocation.
   - The batch files form one contiguous prefix per arm, starting at row 0, with no gap,
     overlap, duplicate id, truncation or cross-arm row.
   - The arm's `complete.json`, if present, matches its batches.
   - The output directory was not deleted, renamed or replaced by a different namespace.

5. **When to use a fresh output namespace.** Start a new `--output` (and, only if the old
   volume itself is unusable, a new Modal Volume) when any of these hold:
   - The data, row order, model revision, adapter bytes, decoding setting, template or
     device changed. `--resume` names the changed field and refuses.
   - The journal is missing (an older run that predates `--save-every`), corrupt, truncated,
     has a gap or overlap, or holds a complete marker without its batches.
   - The output holds `base.predictions.jsonl`, `adapter.predictions.jsonl` or
     `comparison.json` but no journal.
   - The resume directory holds files but no `identity.json`.

   Never delete the old output to "fix" a mismatch; keep it and write the new run beside it.

`--reuse-base` is the dev lane's old shortcut and is not combined with
`--save-every`/`--resume`; leave that command alone. The journal is for the heldout lane,
whose base and adapter both start at row 0.

## The stopped 192-row job

`ap-xT8e6WdLbZsY1El6R7yUqx` ran before this journal existed. Its 16 base responses were
held in process memory and were never written, so they cannot be resumed. The
`test-final-answer` output directory may hold an empty directory or an incomplete result,
but no journal. Start a new output beside it on the same volume:

```bash
python competition/evidence_qa/evaluate.py \
  --adapter /mnt/halo/ft-nemotron-evidence/r2/checkpoints/checkpoint-60 \
  --output /mnt/halo/ft-nemotron-evidence/r2/test-final-answer-r2 \
  --split test --no-thinking \
  --save-every 16
```

The 60-step adapter is untouched. The first container's 15-minute-49-second load is paid
again; the 16 lost rows are regenerated. The old `test-final-answer` directory holds no raw
predictions, so reusing it with `--save-every` would also work; `-r2` keeps the incident
record separate. Keep the old directory for the log.

## Verification

Before spending a GPU, on CPU:

```bash
python competition/evidence_qa/evaluate.py \
  --plan --resume \
  --adapter /path/to/checkpoint-60 \
  --output /path/to/eval \
  --split test --no-thinking
```

The `journal` block must show `resumable: true` and the next row per arm. The command exits
non-zero, naming the changed field or the bad batch, when the journal cannot be resumed. It
checks every pinned field except the chat template and the resolved device, which need the
tokenizer and the run's device; the real run re-checks both.

On the volume, the batch chain must be contiguous:

```bash
find /path/to/eval/resume -name 'batch-*.jsonl' | sort
wc -l /path/to/eval/resume/*/batch-*.jsonl
```

Each name's `start`-`end` range must start at 0, follow the previous file's `end`, and
equal its line count. After a run, `base.predictions.jsonl` and
`adapter.predictions.jsonl` hold 192 rows, `comparison.json` has `run.rows: 192`,
`same_prompts: true` and `arm_differences: []`, and both `complete.json` files exist.

To prove a commit took, kill the container after a batch appears, start a new container and
run the `--plan --resume` command above: the reported `next_row` is the end of the last
committed batch. If it is behind the batch you saw, that commit did not reach the volume.

## What did not change

The train/dev/test rows, the labels, `score.py`, the SFT recipe and the comparison remain
the same. `--limit` is still a smoke check that writes `full_split: false`; a journaled
`--limit 16` pins 16 rows and cannot be resumed as the full 192.
