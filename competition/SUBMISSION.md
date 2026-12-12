# Muse Glimmer 30B packed data preparation with Arrow

## Track

- Team lead: @kangyishuai
- Track: `opt-meta`
- Model: `meta-models/Muse-Glimmer-30B`
- Category: `data-processing`
- Reference row: `muse-glimmer-30b-data-processing-cpu16`
- Best-use tracks: `modal`
- Public fork branch: `codex/halo-opt-meta-glimmer-preprocessing`

## What changed and why

The optional reader loads plain local Parquet text in bounded batches and retains the standard loader for other schemas. The encoder checks token IDs against the configured tokenizer before producing Arrow token columns. Packing workers map a shared token table.

## Result

With 16 pinned CPUs on one H100 PCIe node, throughput rose from 3,060.9 to 13,345.8 rows/s. The reference comparison used three interleaved timed launches per version. Median launch-to-exit time went from 48.5 to 22.9 seconds. The input, ordered output digests and full-launch checks passed. The public image was public.ecr.aws/whitecircle/halo:hopper-1.3.1. The empty-cache baseline and candidate took 84.340 and 58.220 seconds. A separate three-pair run versus our previous implementation improved median throughput by 16.4%, with launch times of 23.8 and 22.6 seconds.

## How to reproduce

Run on one H100 using `public.ecr.aws/whitecircle/halo:hopper-1.3.1` with the baseline `f46dfdbb0bd1217101ed308fd449485d0602d01e` and the submitted code. Budget 0.98 minutes for the candidate run with downloads.

```sh
HALO_ARROW_TEXT_BAKE=1 HALO_DIRECT_TEXT_PARQUET=1 python scripts/benchmarks/reference/compare.py measure muse-glimmer-30b-data-processing-cpu16
```

The pinned input comes from HuggingFaceFW/fineweb-edu (sample-10BT). See the [recorded comparison](results/opt-meta-bounded/report.txt) and [offline verifier](results/opt-meta-bounded/verify_replay.py).

## Platforms used

Earlier development used a Modal H100 node for three measured comparisons per version. The reported run used a single NVIDIA Brev H100 PCIe instance on Hyperstack, with 16 pinned CPUs. It included one warm-up and three timed launches per version. Two additional independent launches included downloads.

## What it builds on

Multiple rows share our Arrow reader and batched encoding code. This measurement covers the model and stage above. Gains across models cannot be added.

No other competition work was reused.

This CPU-only benchmark used 16 CPU cores on a H100 host. The hardware field is blank for the CPU row.

## Limits

Only the fixed text workload was measured. Scratch storage and memory are required. Startup and public download times vary. The data-processing clock does not measure model training.

## Acknowledgment

- Rules read and accepted by: @kangyishuai, 2026-12-02
