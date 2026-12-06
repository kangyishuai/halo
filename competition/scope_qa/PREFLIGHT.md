# Release preflight: clean ft-gpt-oss candidate

Status: a local, uncommitted candidate for the participant's publication decision. `final_review` is
`false`; nothing was committed, pushed, published or sent to a partner. This page records the candidate
boundary, the checks that ran offline, and the gaps that still need a GPU run, an anonymous public entry
or a decision by the participant.

## What the candidate contains

| Path | Role |
| --- | --- |
| `competition/scope_qa/dataset.py` | pinned deterministic training/dev/test generator |
| `competition/scope_qa/audit.py` | independent oracle, pair audit and shortcut probe |
| `competition/scope_qa/sft-gptoss-scope.yaml` | pinned 60-step LoRA recipe |
| `competition/scope_qa/gpt-oss-harmony-2030-01-01.jinja` | shipped Harmony template with the date pinned |
| `competition/scope_qa/load_data.py` | anonymous loader: pinned public HF revision or generator rebuild |
| `competition/scope_qa/sources.json` | the only data source table; all three entries are unpublished |
| `competition/scope_qa/harmony_scoring.py` | final-channel parser and metric aggregation |
| `competition/scope_qa/evaluate_gptoss.py` | base/adapter generation and scoring entry |
| `competition/scope_qa/report.py` | base-vs-adapter report over the frozen test |
| `competition/scope_qa/eval.sh`, `compare_gptoss.sh`, `run_pipeline.sh` | clean-checkout command interface |
| `competition/scope_qa/results.json` | compact three-seed summary, no per-row predictions |
| `competition/scope_qa/PROVENANCE.json` | pinned data, recipe, evidence hashes and publication gaps |
| `competition/scope_qa/tests/`, `verify.py` | offline manifest, rebuild and parser checks |
| `competition/submission.yaml`, `competition/SUBMISSION.md` | filled manifest and one-page description |

## Data and weight boundary

- No training rows, evaluation rows, per-row predictions, model weights or raw job logs are committed.
- `sources.json` is the only data source table. A source is loaded either from the exact public Hugging
  Face repo, 40-hex commit and filename declared under `public`, or rebuilt from the pinned generator.
  Both paths must reproduce the declared SHA-256. Branch names, private repos, implicit tokens and
  unpinned files are refused.
- All three source entries are currently `public: null`; `load_data.py` therefore rebuilds the 480-row
  train split, the 96-row dev diagnostic and the 192-row test split from the pinned generator and checks
  their digests.
- `--fixture` exists only for loader tests. It verifies a small fabricated file, reports `fixture: true`
  and `scoring_allowed: false`, and is never used for a score.
- `results.json` preserves the measured numbers and the SHA-256 of the retained evidence summaries, but
  not the rows or the summaries themselves.

## Retained result

One seed-42 adapter, one H100 80GB, one frozen 192-row test (96 counterfactual pairs), evaluation seeds
0/1/2:

| Eval seed | Base pairs | Adapter pairs | Base answer | Adapter answer | Base refusal | Adapter refusal |
| --- | --- | --- | --- | --- | --- | --- |
| 0 | 14 | 95 | 94 | 95 | 14 | 96 |
| 1 | 18 | 95 | 95 | 95 | 18 | 96 |
| 2 | 14 | 94 | 96 | 96 | 14 | 94 |
| Mean | 15.33 | 94.67 | 95.00 | 95.33 | 15.33 | 95.33 |

The three measurements are evaluation seeds over the same adapter, not three training runs. The frozen
test bytes are byte-identical to the ft-hf entry's R3 test because both entries use the same pinned
`dataset.py`; the candidate discloses the shared harness instead of presenting two independent datasets.

## Offline checks

Run from the root of a clean checkout:

```bash
python3 competition/scope_qa/tests/test_harmony_scoring.py
python3 competition/scope_qa/tests/test_loader.py
python3 competition/scope_qa/tests/test_package.py
python3 competition/scope_qa/verify.py
bash competition/scope_qa/run_pipeline.sh --dry-run
bash competition/scope_qa/eval.sh --adapter="" --seed 2 --dry-run
```

These checks need no GPU, model download, network request or token. They parse the manifest, rebuild all
three splits into a temporary directory, compare their SHA-256, run the audit, replay the real Harmony
final-channel fixtures, check the pinned recipe and template, and fail on a committed data, weight or
log file, a symlink, a file over 10 MB or a secret-shaped string.

Results from this round:

| Check | Result |
| --- | --- |
| `test_harmony_scoring.py` | 8 tests, OK (1 skipped: `jinja2` is not installed on this host; the render test runs in the Halo image) |
| `test_loader.py` | 13 tests, OK |
| `test_package.py` | 26 tests, OK |
| `verify.py` | `ok: true`, 390 checks passed, 0 failed |
| generator rebuild | train 480 rows / 240 pairs `a78b911b...`; dev 96 / 48 `5ca0f2f9...`; test 192 / 96 `b16cfaab...` |
| audit | `ok: true`; pairs 240/48/96; shortcut accuracy under 0.55; no cross-split name or body overlap |
| pipeline and eval dry-runs | both print the loader, training and evaluation commands; an output path inside the repository is refused |
| clean archive | `git archive HEAD` plus this candidate in a temporary tree: all three test files and `verify.py` pass |

## Gaps that still need a GPU run, a public entry or a participant decision

The measured numbers come from one H100. An independent H100 window for the timed clean-clone rerun is
still missing, and no anonymous public entry exists yet. The gaps below separate those from the items
that only the participant can decide.

| # | Gap | What is missing | Owner / condition |
| --- | --- | --- | --- |
| 1 | Public adapter card | A public Hugging Face model repo for the seed-42 adapter, with the competition card, license and base-model revision. `finetune.checkpoint` stays empty until it exists. | Participant creates and publishes the repo; the URL is filled afterwards. |
| 2 | Public training-data card | A public Hugging Face dataset repo for the 480-row train split, or a written decision to rely on the generator rebuild. `finetune.dataset` stays empty until it exists. | Participant decides publish-vs-generator; do not invent a URL. |
| 3 | Public eval-data card | A public Hugging Face dataset repo for the frozen 192 rows, or an explicit acceptance that the loader rebuilds and digest-checks them. `finetune.eval_data` points at `PROVENANCE.json`. | Participant decides; a public card is preferred. |
| 4 | Wall time | `run.minutes` is `null`; the end-to-end command has not been timed. | GPU owner records setup, training and evaluation time. |
| 5 | Clean-clone GPU rerun | The full pipeline has not been rerun from a clean checkout in the public Halo image; only the interface, hashes and manifest were checked offline. | GPU owner, clean checkout, `halo:hopper`. |
| 6 | General regression | No GSM8K or other general-capability check was run. | GPU owner and participant decide whether to add one. |
| 7 | Writeup and anonymous entry | `writeup` is empty; no public Hugging Face Space or Lovable page exists. The judges need a page open without sign-in. | Participant writes and publishes; the URL is filled afterwards. |
| 8 | X post | `finetune.post` is empty; no post exists. | Participant writes and publishes on their word. |
| 9 | Public-fork branch | No public fork branch has been pushed; `SUBMISSION.md` names a local preflight branch only. | Participant authorizes the push. |
| 10 | Trajectories | `trajectories: []`; the scan, redact and compress step has not run. No unchecked trajectory is copied into this candidate. | Participant decides whether to enter the trajectory-judged tracks. |
| 11 | Shared eval file | The frozen test is byte-identical to the ft-hf R3 test. It is disclosed, but the participant must decide whether to keep the shared harness or separate the tracks' data. | Participant decision. |
| 12 | Final review | `final_review` must stay `false` until the participant explicitly authorizes it after reading section 7 of the manifest. | Participant. |
| 13 | Partner tracks | `partner_tracks: []`. No partner claim is made and no partner record is present. | Participant confirms which partner tracks to claim, if any. |
| 14 | License and provenance review | The base-model card and generated-data terms have not been re-read online in this offline round. | Re-check at the pinned revision before publishing. |

## Not in this candidate

- No dataset, per-row prediction file, checkpoint or weight.
- No raw job log, cloud job record, partner canary or partner request/response.
- No agent transcript, dispatch log or trajectory artifact.
- No credential, `.env`, token or account identifier.
- No public URL, mirror or display that does not exist.

## Non-actions

This round performed no network request, GPU run, model inference, account creation, credential read,
purchase, commit, push or publication. The candidate is local and uncommitted for the participant's
review.

## Fixed-checkpoint scoring

Use the public Halo Hopper image. Each command scores one model on the same
generated and digest-checked 192 rows, using the original generation settings.

```bash
python competition/scope_qa/replay.py --arm base --seed 0 --out /tmp/gpt-oss-base-0
python competition/scope_qa/replay.py --arm adapter --seed 0 \
  --adapter-dir /path/to/checkpoint-60 --out /tmp/gpt-oss-adapter-0
```

Repeat with seeds 1 and 2 and use a new output directory per run. Once the model
repository is public, use `--adapter-repo OWNER/NAME --adapter-revision COMMIT_SHA`
in place of `--adapter-dir`. The two adapter files must match the recorded
checkpoint hashes. Add `--plan` to verify the generated test and a local
adapter without loading a model. Public training and evaluation data links are
still pending in the submission manifest.
