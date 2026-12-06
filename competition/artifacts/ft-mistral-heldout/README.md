# ft-mistral held-out result, read back

This directory holds the recorded 60-step Ministral 3 14B cold-chain comparison. It is a private draft: the
adapter, the training data repository, the writeup and the X post are not published, and `final_review` stays
false. `PROVENANCE.json` names the source records and their digests.

The measurement is **one deterministic greedy run per arm**, not three. The test split was scored once after
training; the 48-row dev split was scored once before the test was read. Repeating a greedy run on the same
host produces the same bytes, so three invocations would not be three independent measurements. Independent
repeats and a second training seed are still open, and the manifest records `result.repeats: 1`.

## Protocol

| Item | Value |
|---|---|
| Model | `mistralai/Ministral-3-14B-Instruct-2512-BF16` |
| Revision | `e4cc03482199411cf0051723b3303e2c6a93c8b6` |
| Chat template | `chat_template.jinja`, SHA-256 `17fc5d68ccf26cfaabcd1de8c00d57b2ab3a232c13c6b4db628a5a9e700a2f3c` |
| Test data | `data/test.jsonl`, 192 rows, SHA-256 `5114e0c3fc1f3b2f3c14b07f5f903494b8068b61420317c0f6b2beb71670c9a4` |
| Dev data | `data/dev.jsonl`, 48 rows, SHA-256 `acd7ea2d0c424a00bfcaec21dd6077dd5eebc478dc7044a201397d8ca4bba751` |
| Hardware | one NVIDIA H100 80GB HBM3 |
| Training | 60 steps, batch 1 x gradient accumulation 8, max_length 1024, LoRA r16/alpha32 on q/k/v/o, seed 42 |
| Decoding | greedy, bf16, SDPA, left padding, 64 new tokens, batch 8 |

## Frozen test: 192 rows, 96 pairs

| Arm | Correct | Accuracy | Correct refusals | Missed refusals | Format errors | Restricted hits |
|---|---:|---:|---:|---:|---:|---:|
| Base | 103 | 53.6% | 33 / 64 | 26 | 9 | 10 |
| Adapter | 159 | 82.8% | 64 / 64 | 0 | 0 | 0 |

The paired delta is 56 rows, +29.2 percentage points. The paired bootstrap 95% interval is
`[0.21875, 0.364583]`, the exact McNemar p is `2.63e-13`, and the discordant counts are 61 rows the adapter
fixes against 5 it breaks.

Pair structure by kind (rows on each side, consistency over pairs):

| Pair kind | Pairs | Base correct rows | Adapter correct rows | Base consistency | Adapter consistency |
|---|---:|---:|---:|---:|---:|
| Scope | 64 | 69 | 109 | 20 / 64 | 45 / 64 |
| Range | 32 | 34 | 50 | 3 / 32 | 19 / 32 |

## Adapter errors by form

| Form | Rows | Correct | Correct refusal | Wrong judgment | Wrong value |
|---|---:|---:|---:|---:|---:|
| Lookup | 32 | 16 | 16 | 0 | 0 |
| Difference | 32 | 3 | 16 | 0 | 13 |
| Sum | 32 | 15 | 16 | 0 | 1 |
| Range | 96 | 61 | 16 | 19 | 0 |

The adapter's residual weakness is arithmetic on answerable difference rows (3 of 16 correct), followed by
range-bound judgments (19 of 80 answerable range rows wrong). Lookup and refusal are clean on this split.

## Dev diagnostic: 48 rows, 24 pairs

| Arm | Correct | Accuracy | Scope consistency | Range consistency |
|---|---:|---:|---:|---:|
| Base | 23 | 47.9% | 1 / 16 | 3 / 8 |
| Adapter | 42 | 87.5% | 13 / 16 | 5 / 8 |

Dev was a go/no-go diagnostic before the test was read; it is not held out and is not part of the headline.
Its 5 wrong judgments and 1 wrong value are consistent with the test's residual error pattern.

## What this record does not contain

- Per-row `base.jsonl` / `adapter.jsonl` predictions. They stayed on the remote volume, so per-row error
  inspection requires rerunning `evaluate.py`.
- The training log, adapter weights and merged model. The checkpoint path is recorded in `PROVENANCE.json`.
- A general-capability regression (for example GSM8K). No such check was run.
- Three independent repeats or a second training seed.

`python competition/ft_mistral/verify.py` rechecks the data bytes, the protocol pins and every arithmetic
identity in these two reports, then checks the manifest against them.