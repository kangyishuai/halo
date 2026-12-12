# Using only the tables the analyst selected

A table assistant should answer when every required table is in scope and decline when one is excluded. We adapted Gemma 4 26B-A4B using a 60-step rank-16 LoRA on a synthetic ledger task. The training dataset has 480 rows. The test compares paired prompts with the same contents and question and different table selections.

## H100 result

The test has 192 rows grouped into 96 pairs. Both rows must be correct for a pair to pass. Both models used greedy decoding and the same pinned template, with seeds 42, 43 and 44 and one fixed step-60 checkpoint.

| Check in each replay | Base | With LoRA |
| --- | ---: | ---: |
| Both rows in the pair correct | 74/96 | 90/96 |
| Correct numeric answers | 89/96 | 91/96 |
| Correct out-of-scope refusals | 76/96 | 95/96 |
| Outputs matching a restricted value | 12 | 1 |

The strongest gain was in deciding when to decline. The adapter still returned one restricted value per replay. A system handling private tables should enforce access before reading them. In a local 25-prompt instruction diagnostic, the base passed 21 and the adapter passed 22. Ten new synthetic fiscal questions showed no per-question change under the numeric, refusal and citation checks. These diagnostics accompany the H100 test.

## Reproduce

From the root of this branch, use one H100 in the specified Halo image. The first command repeats training. The loop scores the recorded base and published adapter separately, one seed per process.

```bash
python -B competition/reproduce.py train
for arm in base adapter; do
  for seed in 42 43 44; do
    ARM="$arm" SEED="$seed" python -B competition/reproduce.py eval || exit 1
  done
done
```

Each run prints a new output directory. To choose one, set `OUT` to a fresh absolute path outside the checkout for that invocation. Leave `ADAPTER` unset for the pinned downloads. The adapter run verifies both checkpoint files before generation.

The evaluator verifies the test digest and adapter bytes. It uses Google DeepMind's pinned Gemma 4 BF16 model and public template. Modal supplied the H100 nodes.

Team lead @kangyishuai. [Gemma 4 Apache 2.0 license](https://ai.google.dev/gemma/docs/gemma_4_license)

## Entry details

Track: ft-gemma. Planned public branch: codex/halo-ft-gemma-verified.
[Three-seed receipt](ledger_qa/runs/heldout-three-seeds.json).
Publication and asset links await approval.

## Acknowledgment

- Rules read and accepted by: @kangyishuai, 2026-12-02
