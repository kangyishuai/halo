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

Use the final submission checkout for both the base model and the adapter. The evaluation script uses the same template and 64-token cap for both models. Decoding is greedy, so temperature and top_p are inactive. Each seed replays the fixed checkpoint.

From the root of this branch, use one H100 in the Halo image `public.ecr.aws/whitecircle/halo:hopper-1.3.0`. The first command repeats training. The loop scores the recorded base and published adapter separately, one seed per process.

```bash
python -B competition/reproduce.py train
for arm in base adapter; do
  for seed in 42 43 44; do
    ARM="$arm" SEED="$seed" python -B competition/reproduce.py eval || exit 1
  done
done
```

Each run prints a new output directory. To choose one, set `OUT` to a fresh absolute path outside the checkout for that invocation. Leave `ADAPTER` unset for the pinned downloads. The adapter run verifies both checkpoint files before generation.

The evaluator verifies the test digest and adapter bytes. It uses Google DeepMind's pinned Gemma 4 BF16 model and public template.

Team lead @kangyishuai. [Gemma 4 Apache 2.0 license](https://ai.google.dev/gemma/docs/gemma_4_license)

## Entry details

Track: ft-gemma. Public branch: codex/halo-ft-gemma-verified.
[Deterministic replay receipt](ledger_qa/runs/heldout-three-seeds.json).
The fixed artifact URLs are in the submission manifest.

## Platforms used

Modal provided one H100 for three paired evaluations of 192 rows per arm and seed.

## Acknowledgment

- Rules read and accepted by: @kangyishuai, 2026-12-02
