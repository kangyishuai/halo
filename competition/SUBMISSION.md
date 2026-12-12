# GPT-OSS 20B packed data preparation with Arrow

## Track

- Team lead: @kangyishuai
- Track: `opt-gpt-oss`
- Model: `openai/gpt-oss-20b`
- Category: `data-processing`
- Reference row: `gpt-oss-20b-data-processing-cpu16`
- Best-use tracks: `modal`
- Public fork branch: `codex/halo-opt-gpt-oss-bake`

## What changed and why

The optional reader loads plain local Parquet text in bounded batches and retains the standard loader for other schemas. The encoder checks token IDs against the configured tokenizer before producing Arrow token columns. Packing workers map a shared token table. Within each encoded batch, the new path writes each row and its end token directly into one contiguous buffer. It checks bounds before converting to 32-bit integers, reuses an immutable mask and retains the generic conversion for incompatible layouts.

## Result

With 16 pinned CPUs on one H100 PCIe node, throughput rose from 3,054.3 to 15,042.1 rows/s. The reference comparison used three interleaved timed launches per version. Median launch-to-exit time went from 47.4 to 21.5 seconds. The input, ordered output digests and full-launch checks passed. The public image was public.ecr.aws/whitecircle/halo:hopper-1.3.0. The empty-cache baseline and candidate took 82.583 and 57.274 seconds. A separate three-pair run versus our previous implementation improved median throughput by 7.2%, with launch times of 21.8 and 21.3 seconds.

## How to reproduce

Run on one H100 using `public.ecr.aws/whitecircle/halo:hopper-1.3.0` with the baseline `db5cca3f2f529557a50dc9c76d116469dfbbdb32` and the submitted code. Budget 0.96 minutes for the candidate run with downloads.

```sh
HALO_ARROW_TEXT_BAKE=1 HALO_DIRECT_TEXT_PARQUET=1 python scripts/benchmarks/reference/compare.py measure gpt-oss-20b-data-processing-cpu16
```

The pinned input comes from HuggingFaceFW/fineweb-edu (sample-10BT). See the [recorded comparison](results/opt-gpt-oss-dense/report.txt) and [offline verifier](results/opt-gpt-oss-dense/verify_replay.py).

## Platforms used

Earlier development used a Modal H100 node for three measured comparisons per version. The reported run used a single NVIDIA Brev H100 PCIe instance on Hyperstack, with 16 pinned CPUs. It included one warm-up and three timed launches per version. Two additional independent launches included downloads.

## What it builds on

Multiple rows share our Arrow reader and batched encoding code. This measurement covers the model and stage above. Gains across models cannot be added.

The code here was developed independently. The implementation builds on the Halo loader and its supported tokenizers.

This CPU-only benchmark used 16 CPU cores on a H100 host. The hardware field is blank for the CPU row.

## Limits

Only the fixed text workload was measured. Scratch storage and memory are required. Startup and public download times vary. The data-processing clock does not measure model training.

## Acknowledgment

- Rules read and accepted by: @kangyishuai, 2026-12-02
