# Mistral Small 4 packed data preparation with Arrow

## Track

- Team lead: @kangyishuai
- Track: `opt-mistral`
- Model: `mistralai/Mistral-Small-4-119B-2603`
- Category: `data-processing`
- Reference row: `mistral-small-4-data-processing-cpu16`
- Best-use tracks: `modal`, `lovable`
- Public fork branch: `codex/halo-opt-mistral-preprocessing`

## What changed and why

The optional reader loads plain local Parquet text in bounded batches and retains the standard loader for other schemas. The encoder checks token IDs against the configured tokenizer before producing Arrow token columns. Rows with characters newly assigned in Unicode 16 or 17 send their batches through the configured tokenizer. A large affected fraction sends the whole split through that path.

## Result

With 16 pinned CPUs on one H100 PCIe node, throughput rose from 3,275.6 to 13,178.7 rows/s. The reference comparison used three interleaved timed launches per version. Median launch-to-exit time went from 45.3 to 22.4 seconds. The input, ordered output digests and full-launch checks passed. The public image was public.ecr.aws/whitecircle/halo:hopper-1.3.0. The empty-cache baseline and candidate took 81.272 and 58.282 seconds. A separate three-pair run versus our previous implementation improved median throughput by 7.0%, with launch times of 22.8 and 22.4 seconds.

## How to reproduce

Run on one H100 using `public.ecr.aws/whitecircle/halo:hopper-1.3.0` with the baseline `db5cca3f2f529557a50dc9c76d116469dfbbdb32` and the submitted code. Budget 0.98 minutes for the candidate run with downloads.

```sh
HALO_ARROW_TEXT_BAKE=1 HALO_DIRECT_TEXT_PARQUET=1 python scripts/benchmarks/reference/compare.py measure mistral-small-4-data-processing-cpu16
```

The pinned input comes from HuggingFaceFW/fineweb-edu (sample-10BT). See the [recorded comparison](results/opt-mistral-bounded/report.txt) and [offline verifier](results/opt-mistral-bounded/verify_replay.py).

## Platforms used

Earlier development used a Modal H100 node for three measured comparisons per version. The reported run used a single NVIDIA Brev H100 PCIe instance on Hyperstack, with 16 pinned CPUs. It included one warm-up and three timed launches per version. Two additional independent launches included downloads.

## What it builds on

Multiple rows share our Arrow reader and batched encoding code. This measurement covers the model and stage above. Gains across models cannot be added.

- https://huggingface.co/spaces/shiran-yu/halo-opt-nemotron/blob/2554275298e7613a585f99a5ddc9b7f52761446d/index.html
- https://www.unicode.org/Public/17.0.0/ucd/DerivedAge.txt

The Unicode guard uses DerivedAge 17.0.0. The manifest credits the compatibility report that motivated the test and the Unicode data.

This CPU-only benchmark used 16 CPU cores on a H100 host. The hardware field is blank for the CPU row.

## Limits

Only the fixed text workload was measured. Scratch storage and memory are required. Startup and public download times vary. The data-processing clock does not measure model training.

## Acknowledgment

- Rules read and accepted by: @kangyishuai, 2026-12-02

## Lovable results viewer

Lovable built the interactive results viewer. It shows the benchmark comparison, hardware, fixed submission and reproduction command. The [public Lovable preview](https://halo-benchmark-compass.lovable.app/) was checked without signing in.

[Lovable app source](https://github.com/kangyishuai/halo-benchmark-compass/tree/5ccaec99c1cb94b3d31a2a77054bb718501036bc)
