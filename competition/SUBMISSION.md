# Qwen3 4B tokenization with parallel Parquet reads

## Track

- Team lead: @kangyishuai
- Track: `opt-hf`
- Model: `Qwen/Qwen3-4B-Instruct-2507`
- Category: `tokenization`
- Reference row: `qwen3-4b-tokenization-cpu16`
- Best-use tracks: `modal`
- Public fork branch: `codex/halo-opt-hf-qwen-tokenization`

## What changed and why

With one large row group, adding row-group readers cannot split up the text. The loader sends supported Parquet pages to workers and puts the decoded values back in file order. An encoder is built while the data loads. Halo checks the encoder against the configured tokenizer before using it to emit token IDs in Arrow batches. Compilation, setup and tokenization stay inside the reference clock.

## Result

Whole sample, 100,000 rows and 103,997,880 tokens. Median throughput rose from 2,617,984.2 to 36,165,513.7 text tokens/s (13.81×). Median time including tokenizer and sample loading fell from 39.724 to 2.876 s. Median worker time from launch to exit fell from 59.6 to 23.3 s, saving 36.3 s. All 391 ordered token blocks matched the reference in every launch. The entire comparison, including the two discarded warm-ups and three timed pairs, took 380.2 s.

## How to reproduce

Use `public.ecr.aws/whitecircle/halo:hopper-1.3.0` with one H100 PCIe host and 16 pinned CPUs. The node has one GPU. This row runs on CPU only, so the GPU hardware field is blank. Run this command in a clean checkout of the submitted code and again at `db5cca3f2f529557a50dc9c76d116469dfbbdb32`.

```sh
HALO_ARROW_TEXT_BAKE=1 HALO_DIRECT_TEXT_PARQUET=1 HALO_OVERLAP_TEXT=1 HALO_PARALLEL_PAGES=1 python scripts/benchmarks/reference/compare.py measure qwen3-4b-tokenization-cpu16
```

We did not time the standalone measure command from an empty cache on the original H100 host. The reported comparison runs several workers in one invocation. The ratio above compares our complete implementation with the pinned Halo base on the same H100 host. On the separate TAI host, the gain over our own previous implementation was 1.88× in three paired runs. With no C compiler available, the fallback reader produced the same token IDs. On that second host the empty-cache reference and candidate commands took 571.8 and 589.8 s through a proxy. The first candidate invocation timed out at 720 s before the worker launch message. With the original inputs reusable from the second invocation, four serial commands completed in 911.2 s on that TAI host. The row uses HuggingFaceFW/fineweb-edu (sample-10BT). See [the report](results/opt-hf-parallel/report.txt) and [the offline checks](results/opt-hf-parallel/verify_replay.py).

## Platforms used

Modal provided an H100 for earlier development with three measured comparisons per version. The reported comparison used 16 pinned CPUs on one NVIDIA Brev H100 PCIe host supplied by MASSEDCOMPUTE. TAI hosted separate x86 CPU checks on an A800 node.

## What it builds on

[Public Qwen timings](https://huggingface.co/spaces/josephmayo/halo-opt-hf-qwen3-preparation/blob/de6335202034d8ab96159e82427c0b01352a8416/qwen-90.md) and [the supporting record](https://github.com/josepha-mayo/halo/blob/opt-hf-tokenization-evidence/competition/evidence/qwen-90/verification.json) prompted us to examine loading costs. We developed the reader and overlap logic independently. Six source files are byte-identical across the three measured models. The [cross-model table](results/opt-hf-parallel/cross-model.json) keeps each row and its baseline separate.

## Limits

Only the fixed raw-text workload was timed. Startup and downloads can dominate a fresh run. The optional reader requires a compatible file, memory for decoded pages and a C compiler. It falls back on unsupported input. Training time was not measured.

## Acknowledgment

- Rules read and accepted by: @kangyishuai, 2026-12-02
