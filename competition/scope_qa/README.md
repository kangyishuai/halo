# Scope-QA package

The candidate is a LoRA adapter for `Qwen/Qwen3-4B-Instruct-2507` on a synthetic table-scope QA task.
Training and evaluation deliberately use different generator versions:

| Use | Path | Provenance |
| --- | --- | --- |
| R2 training generator | `r2/generator.py` | `competition/scope_qa/dataset.py` at `65cb355f` |
| R2 training config | `r2/sft.yaml` | `competition/scope_qa/sft.yaml` at `65cb355f` |
| R3 evaluation generator | `dataset.py` | `competition/scope_qa/dataset.py` at `c045a456` |

`r2/PROVENANCE.json` and `r3/PROVENANCE.json` hold the SHA-256 of every pinned file and the regenerated split
hashes. `train_r2.sh` reads only the R2 source; `eval.sh` reads only the R3 source. Neither entry point reads a
committed JSONL file: `load_data.py` rebuilds the split from its pinned generator or downloads the exact
public Hugging Face revision declared in `sources.json`, then checks the declared digest.

## Commands

```bash
# Rebuild R2 data, train seed 42, evaluate base and adapter on the frozen R3 rows.
bash competition/scope_qa/run_pipeline.sh --seed 42

# Train only.
bash competition/scope_qa/train_r2.sh --seed 42

# Score any public base and local/Hub adapter; omit --adapter for the base model.
bash competition/scope_qa/eval.sh \
  --base Qwen/Qwen3-4B-Instruct-2507 \
  --adapter /path/to/checkpoint-60 \
  --seed 42
```

Outputs default to `${TMPDIR:-/tmp}/ft-hf-scope-*`, outside the repository tree. `eval.sh` disables implicit
HuggingFace tokens and telemetry. Evaluation is greedy: `--seed` is validated and seeds the runtime, but it
does not change the decoded tokens.

`run_pipeline.sh` writes `train/checkpoints/checkpoint-60`, `eval-base/summary.json`,
`eval-adapter/summary.json` and `report.json`. The headline is `both_correct` over `pair_count`; the row-level
`counts` keep false refusals and out-of-scope outputs visible.

## Data sources

`sources.json` is the only data source table. Each entry names the row count, the expected SHA-256, the pinned
generator, and optionally a public Hugging Face source:

```json
"public": {"repo": "owner/dataset", "revision": "<40-hex commit>", "filename": "test.jsonl"}
```

Both entries are currently `public: null`. The loader therefore rebuilds them and checks the digests. A public
entry must pin a 40-hex commit; a branch, tag, private repo or unpinned file is refused. `--mode public` fails
loudly while a source is unpublished, and `--mode generate` always uses the generator.

`load_data.py --fixture <file> --sha256 <digest>` is for local loader tests only. It marks the result
`fixture: true` and `scoring_allowed: false`; it is never a scoring path.

## Error evidence

The compact summary in `results.json` keeps the cross-arm numbers, the six seed-42 error IDs (five false
refusals and one out-of-scope number) and the SHA-256 of the source evidence. Per-row predictions and the
packaged backup at `b67fe87a` stay outside this candidate.

## Static checks

```bash
python3 competition/scope_qa/tests/test_loader.py
python3 competition/scope_qa/tests/test_package.py
python3 competition/scope_qa/verify.py
```

The tests regenerate both R2 and R3 data, compare hashes, exercise the pure scoring rules and the loader's
error paths, dry-run the shell entries, and validate the manifest and its reported numbers. They need no GPU,
model download, network request or token. `verify.py` is the same check as one command and also prints the
original/product/seed paths.

## Evaluation, usage and downloads

Start with [the branch instructions](../SUBMISSION.md) and [the manifest](../submission.yaml).
The training and single-model evaluation commands run from the repository root.
The offline loader can regenerate the pinned splits. The manifest separately identifies their Hub versions.

[Partner evidence](partner_sources.json) records how each platform was used, which files can be checked
in the branch and which are available from the selected writeup. To check a download, compare its SHA-256
with the entry for that filename. Run the verifier in a fresh directory after unpacking the comparison.
The White Circle comparison comes from a separate reward experiment. It does not change the primary score.

[Redacted routing receipt](../partner_evidence/nebius/routing.json) covers the four requests. The paired model outputs come from a local run.
