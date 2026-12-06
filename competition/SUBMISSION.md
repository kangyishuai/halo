# Cold-chain table QA with Ministral 3 14B

Track: `ft-mistral`. Team lead: @kangyishuai. Candidate pending approval for the public fork branch `codex/halo-ft-mistral-independent`.

When a user selects tables, the assistant should use the selected tables and decline a question if an essential table is excluded. We trained a rank-16 attention LoRA for 60 steps on 240 synthetic cold-chain ledger rows. The task covers lookups, sums, differences and range judgments.

## Results

On 192 new scene-disjoint test rows, the base model scored **102/192** and the trained model **148/192** in each of three runs on an H100. Each run recovered 55 rows and regressed on 9. Correct refusals rose from 31 to 64, range judgments from 42 to 54 and numeric answers from 29 to 30. Restricted-value hits fell from 11 to 0. Range pairs improved from 3/32 to 14/32, below our internal 70% target.

All three greedy evaluations used the same seed-42 checkpoint. The new table scenes were checked against training and previous diagnostics. The earlier evaluation reused training scenes and its results are excluded. [Replay receipt](artifacts/ft-mistral-independent/replay.json)

## Reproduce

In the Halo Hopper image on one H100, set ADAPTER to the public adapter ID or a local path for the trained arm. Leave it unset to measure the base. Use evaluation seeds 20300101, 20300102 and 20300103 and a new output path for every arm and seed.

```bash
bash competition/ft_mistral/eval_entry.sh --output "$OUT" --seed "$SEED" ${ADAPTER:+--adapter "$ADAPTER"}
```

The evaluator pins the base model and checks the template SHA-256. The source model is the Apache-2.0 `mistralai/Ministral-3-14B-Instruct-2512-BF16`. The training data are synthetic. Modal hosted the H100 evaluations. Public checkpoint, dataset, writeup and post links remain pending.

## Acknowledgment

- Rules read and accepted by: @kangyishuai, 2026-12-02
