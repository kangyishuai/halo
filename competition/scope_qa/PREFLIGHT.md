# Historical package preflight

This note records the initial private draft. See [the current guide](../SUBMISSION.md) for commands and [the evidence index](partner_sources.json) for the selected partners.

# ft-hf clean candidate: preflight and open gaps

Status: a clean candidate for main-session sign-off. `final_review` is `false`; nothing
was committed, pushed, published or sent to a partner. This page records the boundary of
the candidate and the gaps that need a formal card, a sponsor decision or a GPU run.

## What the candidate contains

| Path | Role |
| --- | --- |
| `competition/scope_qa/r2/generator.py` | pinned R2 training-data generator (`65cb355f`) |
| `competition/scope_qa/r2/sft.yaml` | pinned 60-step LoRA recipe |
| `competition/scope_qa/dataset.py` | pinned R3 evaluation-data generator (`c045a456`) |
| `competition/scope_qa/scoring.py` | outcome taxonomy and pair aggregation |
| `competition/scope_qa/evaluate.py` | greedy base/adapter evaluation with a digest check |
| `competition/scope_qa/report.py` | base-vs-adapter report |
| `competition/scope_qa/materialize_config.py` | writes a runtime config with absolute paths |
| `competition/scope_qa/audit.py` | pair, balance and shortcut audit for generated rows |
| `competition/scope_qa/load_data.py` | anonymous pinned-source loader (public HF or generator rebuild) |
| `competition/scope_qa/sources.json` | the only data source table; both entries currently unpublished |
| `competition/scope_qa/results.json` | compact cross-arm summary, no per-row predictions |
| `competition/scope_qa/partner_sources.json` | metadata-only partner source table, not a manifest section |
| `competition/scope_qa/train_r2.sh`, `eval.sh`, `run_pipeline.sh` | clean-checkout command interface |
| `competition/scope_qa/tests/` | offline package and loader checks |
| `competition/submission.yaml`, `competition/SUBMISSION.md` | filled ft-hf manifest and one-page description |

## Data and weight boundary

- No training rows, evaluation rows, per-row predictions or model weights are committed.
  `competition/` holds code, records and summaries only.
- `sources.json` is the only data source table. A source is loaded either from the exact
  public Hugging Face repo, 40-hex commit and filename declared under `public`, or rebuilt
  from the pinned generator. Both paths must reproduce the declared SHA-256. Branch names,
  private repos, implicit tokens and unpinned files are refused.
- Both source entries are currently `public: null`; `load_data.py` therefore rebuilds the
  R2 training split and the R3 eval split from their pinned generators and checks the
  digests `6334ba4c...` and `b16cfaab...`.
- `--fixture` exists only for the loader tests. It verifies a small fabricated file,
  reports `fixture: true` and `scoring_allowed: false`, and is never used for a score.
- `competition/scope_qa/results.json` preserves the measured numbers and the SHA-256 of
  the source evidence, but not the rows themselves. The packaged backup at
  `b67fe87a` is read-only; it was not deleted, rewritten or copied wholesale.

## Verified paths

| Item | Value |
| --- | --- |
| original model | `Qwen/Qwen3-4B-Instruct-2507` at `cdbee75f17c01a7cc42f958dc650907174af0554` |
| product | seed-42 LoRA adapter; currently unpublished (`finetune.checkpoint` is empty) |
| seed | `42` primary; `101` and `211` are cross-seed checks |
| training rows | 480 rows, SHA-256 `6334ba4c38b8fae218323c7734421de61e86d5c644eedab0c7b2b672a93f842b` |
| eval rows | 192 rows / 96 pairs, SHA-256 `b16cfaabf62881a2f4c18fa6a1112597945b7919e1e0a7ff7d394424f84bf7fc` |
| upstream kit | `scripts/benchmarks/reference/` and `competition/setup.sh` are kept |

## Offline checks

Run from the root of a clean checkout:

```bash
python3 competition/scope_qa/tests/test_loader.py
python3 competition/scope_qa/tests/test_package.py
python3 competition/scope_qa/verify.py
bash competition/scope_qa/run_pipeline.sh --seed 42 --dry-run
bash competition/scope_qa/train_r2.sh --seed 42 --dry-run
bash competition/scope_qa/eval.sh --adapter="${ADAPTER:-}" --seed 42 --dry-run
```

These checks need no GPU, model download, network request or token. `verify.py` also
regenerates both splits into a temporary directory, compares their SHA-256, checks the
manifest keys and values, and fails on a committed data/weight file, a symlink, a file
over 10 MB or a secret-shaped string.

Results from this round:

| Check | Result |
| --- | --- |
| `tests/test_loader.py` | 12 tests, OK |
| `tests/test_package.py` | 24 tests, OK |
| `verify.py` | `ok: true`, 230 checks passed, 0 failed |
| `run_pipeline.sh --dry-run` | pipeline, train and eval interfaces print their commands |
| generator rebuild | R2 train `6334ba4c...` (480 rows), R3 test `b16cfaab...` (192 rows / 96 pairs) |
| clean archive | `git archive HEAD` plus this candidate copied into a temporary tree: both test files, `verify.py` and all three dry-runs pass |

The clean-archive run is not a Git commit: the worktree stays uncommitted for sign-off. It
also does not replace the GPU clean-clone run still listed as a gap below.

## Gaps that need a formal card or a sponsor decision

| # | Gap | What is missing | Owner / condition |
| --- | --- | --- | --- |
| 1 | Public adapter card | A public Hugging Face model repo for the seed-42 adapter, with the competition card, license and base-model revision. `finetune.checkpoint` stays empty until it exists. | Participant creates and publishes the repo; main session then fills the URL. |
| 2 | Public training-data card | A public Hugging Face dataset repo for the 480-row R2 training split, or a written decision to rely on the generator rebuild. `sources.json` needs the repo, 40-hex revision and filename, and `finetune.dataset` needs the URL. | Participant and sponsor decide publish-vs-generator; do not invent a URL. |
| 3 | Public eval-data card | A public Hugging Face dataset repo for the frozen R3 rows, or an explicit acceptance that the loader rebuilds and digest-checks them. `finetune.eval_data` currently points at the provenance record. | Participant and sponsor decide; a public card is preferred. |
| 4 | Three-repeat measurement | `result.repeats` is `1`; the template asks for at least three measurements per side. Three clean summaries, or an organizer ruling for a post-training track. | GPU owner, one H100 window. |
| 5 | Wall time | `run.minutes` is `null`; the end-to-end command has not been timed. | GPU owner records setup, training and evaluation time. |
| 6 | Clean-clone GPU rerun | The full pipeline has not been rerun from a clean checkout in the public Halo image; only the interface, hashes and manifest were checked offline. | GPU owner, clean checkout, `halo:hopper`. |
| 7 | Writeup and X post | `writeup` and `finetune.post` are empty. | Participant writes and publishes; main session fills the URLs. |
| 8 | Public-fork branch | No branch has been pushed; `competition/SUBMISSION.md` names a draft branch only. | Participant authorizes the push. |
| 9 | Trajectories | `trajectories: []`; the scan/redact/compress step has not run. | Participant decides whether to enter the trajectory-judged tracks. |
| 10 | Shared eval file | The R3 test is byte-identical to the ft-gpt-oss R3 test; it must be disclosed as a shared harness or the tracks must use separate data. | Sponsor decision; do not present it as two independent datasets. |
| 11 | Partner tracks | `partner_tracks: []`. Modal, OpenRouter and Firecrawl use is recorded only in `partner_sources.json`; no partner claim is made. Raw partner records and keys stay outside the candidate. | Participant and sponsor confirm which partner tracks to claim before editing the manifest. |
| 12 | Final review | `final_review` must stay `false` until the participant explicitly authorizes it in the same conversation, after reading section 7 of the manifest. | Participant. |
| 13 | License and provenance review | The Qwen model card, GSM8K revision and generated-data terms have not been re-read online in this offline round. | Re-check at the pinned revisions before publishing. |

## Not in this candidate

- No partner key, raw partner request/response record or partner demo.
- No raw agent transcript or dispatch log.
- No dataset, per-row prediction file, checkpoint or weight.
- No credential, `.env`, token or account identifier.

## Non-actions

This round performed no network request, GPU run, model inference, account creation,
credential read, purchase, commit, push or publication. The candidate is local and
uncommitted for main-session review.
