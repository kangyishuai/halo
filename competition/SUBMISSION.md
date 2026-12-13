# Faster packed text preparation for Nemotron 3.5 Lightning

## Track

- Team lead: @kangyishuai
- Track: `opt-nemotron`
- Model: `nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16`
- Category: `data-processing`
- Reference row: `nemotron-3.5-lightning-data-processing-cpu16`
- Best-use tracks: `modal`
- Public fork branch: `codex/halo-opt-nemotron-cpu16`

## What changed and why

Reading text and preparing an encoder can overlap. Halo decodes eligible local Parquet pages in parallel and collects them in order. A checked batch encoder writes token IDs to a shared Arrow table for packing. Unsupported inputs retain the fallback path.

## Result

Whole sample on 16 CPU cores, one warm-up and three timed launches per side. Throughput rose from 2,956.2 to 18,076.6 rows/s (6.1148×). Median launch-to-exit time fell from 53.0 to 25.3 seconds. All 88 ordered blocks matched.

## How to reproduce

Run on one H100 host in `public.ecr.aws/whitecircle/halo:hopper-1.3.0`. Allow 1.39 minutes for a candidate invocation with downloads. See the [report](results/opt-nemotron-overlap/report.txt).

```sh
HALO_ARROW_TEXT_BAKE=1 HALO_DIRECT_TEXT_PARQUET=1 HALO_OVERLAP_TEXT=1 HALO_PARALLEL_PAGES=1 python scripts/benchmarks/reference/compare.py measure nemotron-3.5-lightning-data-processing-cpu16
```

## Platforms used

Modal hosted earlier H200 development. We used one Brev H100 PCIe host supplied by MASSEDCOMPUTE for the reported CPU measurement. TAI hosted a separate A800 comparison.

## What it builds on

- https://huggingface.co/spaces/shiran-yu/halo-opt-nemotron/blob/2554275298e7613a585f99a5ddc9b7f52761446d/index.html
- https://www.unicode.org/Public/17.0.0/ucd/DerivedAge.txt

The compatibility report prompted the Unicode check. See the [Unicode notice](results/opt-nemotron-unicode/UNICODE-LICENSE.txt).

## Limits

This text path needs scratch space. Compiling the optional reader requires a C compiler. Download times vary. We did not measure model training.

## Acknowledgment

- Rules read and accepted by: @kangyishuai, 2026-12-02
