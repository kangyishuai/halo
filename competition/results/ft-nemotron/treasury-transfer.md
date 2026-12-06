# Transfer to Treasury reports

We tested the same checkpoint-60 adapter and base model on ten unseen items
derived from the US Treasury Daily Treasury Statement. Each item had a numeric
prompt and a separate prompt that also requested evidence IDs. The two prompt
types share questions and have separate scores.

| Check | Base | Adapter |
| --- | ---: | ---: |
| Numeric prompts, correct values | 2/5 | 3/5 |
| Numeric prompts, correct refusals | 2/5 | 4/5 |
| Numeric prompts, invalid formats | 4/10 | 2/10 |
| Evidence prompts, correct values | 4/5 | 4/5 |
| Evidence prompts, correct refusals | 2/5 | 2/5 |
| Evidence sets exactly correct | 6/10 | 6/10 |

One A800 ran both arms with matching prompt and input-token digests, BF16,
SDPA, greedy decoding and no thinking. All 40 completions finished without
truncation. The transfer sample shows gains on the numeric prompts and equal
scores on the evidence prompts. The H200 synthetic held-out results are reported
in the separate [H200 receipt](h200-evidence.json).

- Dataset source: [Daily Treasury Statement](https://fiscaldata.treasury.gov/datasets/daily-treasury-statement/)
- Prompt file SHA-256 `066fec739cef0307a7385324adefbe1049bc1b83e92db74329ff5f3462fb5402`.
- Scoring report SHA-256 `51de4fcf7cd9497159d1c103029e3689613d0d5168d3a60ec59e62b19c1525a4`.
