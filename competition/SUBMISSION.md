# Gemma 4 26B A4B tokenization with parallel Parquet reads

## Track

- Team lead: @kangyishuai
- Track: `opt-gemma`
- Model: `google/gemma-4-26B-A4B-it`
- Category: `tokenization`
- Reference row: `gemma4-26b-a4b-tokenization-cpu16`
- Best-use tracks: `modal`
- Public fork branch: `codex/halo-opt-gemma-tokenization`

## What changed and why

The optional Gemma loader checks the exact library versions and tokenizer assets before taking a shorter construction path. A mismatch returns control to the regular loader. The input reader in Halo decodes compatible local Parquet pages concurrently, then restores their original order. An encoder is built while the data loads. Halo checks the encoder against the configured tokenizer before using it to emit token IDs in Arrow batches. Compilation, setup and tokenization stay inside the reference clock.

## Result

Whole sample, 100,000 rows and 103,527,061 tokens. Median throughput rose from 2,689,603.9 to 20,927,453.4 text tokens/s (7.78×). Median time including tokenizer and sample loading fell from 38.492 to 4.947 s. Median worker time from launch to exit fell from 57.7 to 23.0 s, saving 34.7 s. All 391 ordered token blocks matched the reference in every launch. The entire comparison, including the two discarded warm-ups and three timed pairs, took 386.9 s.

## How to reproduce

Use `public.ecr.aws/whitecircle/halo:hopper-1.3.0` with one H100 PCIe host and 16 pinned CPUs. The node has one GPU. This row runs on CPU only, so the GPU hardware field is blank. Run this command in a clean checkout of the submitted code and again at `db5cca3f2f529557a50dc9c76d116469dfbbdb32`.

```sh
HALO_ARROW_TEXT_BAKE=1 HALO_DIRECT_TEXT_PARQUET=1 HALO_OVERLAP_TEXT=1 HALO_PARALLEL_PAGES=1 HALO_LOCAL_GEMMA=1 python scripts/benchmarks/reference/compare.py measure gemma4-26b-a4b-tokenization-cpu16
```

We did not time the standalone measure command from an empty cache on the original H100 host. The reported comparison runs several workers in one invocation. The ratio above compares our complete implementation with the pinned Halo base on the same H100 host. On the separate TAI host, the gain over our own previous implementation was 1.90× in three paired runs. With no C compiler available, the fallback reader produced the same token IDs. On that second host the empty-cache reference and candidate commands took 566.9 and 498.1 s through a proxy. The row uses HuggingFaceFW/fineweb-edu (sample-10BT). See [the report](results/opt-gemma-parallel/report.txt) and [the offline checks](results/opt-gemma-parallel/verify_replay.py).

## Platforms used

Modal provided an H100 for earlier development with three measured comparisons per version. The reported comparison used 16 pinned CPUs on one NVIDIA Brev H100 PCIe host supplied by MASSEDCOMPUTE. TAI hosted separate x86 CPU checks on an A800 node.

## What it builds on

[Public Qwen timings](https://huggingface.co/spaces/josephmayo/halo-opt-hf-qwen3-preparation/blob/de6335202034d8ab96159e82427c0b01352a8416/qwen-90.md) and [the supporting record](https://github.com/josepha-mayo/halo/blob/opt-hf-tokenization-evidence/competition/evidence/qwen-90/verification.json) prompted us to examine loading costs. We developed the reader and overlap logic independently. Six source files are byte-identical across the three measured models. The [cross-model table](results/opt-gemma-parallel/cross-model.json) keeps each row and its baseline separate.

## Limits

Only the fixed raw-text workload was timed. Startup and downloads can dominate a fresh run. The optional reader requires a compatible file, memory for decoded pages and a C compiler. It falls back on unsupported input. Training time was not measured.

## Acknowledgment

- Rules read and accepted by: @kangyishuai, 2026-12-02
