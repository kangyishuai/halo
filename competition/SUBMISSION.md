# Cold-chain table QA with Ministral 3 14B

Track: `ft-mistral`. Team lead: @kangyishuai. Candidate pending approval for the public fork branch `codex/halo-ft-mistral-independent`.

When a user selects tables, the assistant should use the selected tables and decline a question if an essential table is excluded. We trained a rank-16 attention LoRA for 60 steps on 240 synthetic cold-chain ledger rows. The task covers lookups, sums, differences and range judgments.

## Results

On 192 new scene-disjoint test rows, the base model scored **102/192** and the trained model **148/192** in each of three runs on an H100. Each run recovered 55 rows and regressed on 9. Correct refusals rose from 31 to 64, range judgments from 42 to 54 and numeric answers from 29 to 30. Restricted-value hits fell from 11 to 0. Range pairs improved from 3/32 to 14/32, below our internal 70% target.

All three greedy evaluations used the same seed-42 checkpoint. The new table scenes were checked against training and previous diagnostics. The earlier evaluation reused training scenes and its results are excluded. [Replay receipt](artifacts/ft-mistral-independent/replay.json)

## Reproduce

Use the final submission checkout for both the base model and the adapter. The entry script sets the generation limit to 64 new tokens for both models. It overrides the standalone evaluator’s 12-token default. Both models decode greedily with the same pinned template. Temperature and top_p are inactive.

From the root of this branch, use one H100 in the Halo image `public.ecr.aws/whitecircle/halo:hopper-1.3.0`. The first command repeats training. The loop scores the recorded base and published adapter separately, one seed per process.

```bash
python -B competition/reproduce.py train
for arm in base adapter; do
  for seed in 20300101 20300102 20300103; do
    ARM="$arm" SEED="$seed" python -B competition/reproduce.py eval || exit 1
  done
done
```

Each run prints a new output directory. To choose one, set `OUT` to a fresh absolute path outside the checkout for that invocation. Leave `ADAPTER` unset for the pinned downloads. The adapter run verifies both checkpoint files before generation.

The evaluator pins the base model and checks the template SHA-256. The source model is the Apache-2.0 `mistralai/Ministral-3-14B-Instruct-2512-BF16`. The training data are synthetic. Public checkpoint, dataset, writeup and post links remain pending.

## Platforms used

Modal provided one H100 for three paired evaluations with the frozen 192-row set.

## Acknowledgment

- Rules read and accepted by: @kangyishuai, 2026-12-02
