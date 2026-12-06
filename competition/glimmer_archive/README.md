# Archive evidence and citations

This Halo LoRA learns a fixed archive protocol for exact answers, citations and evidence-based refusal. Use the public Halo Blackwell image and one B200. `run_pipeline.sh` builds the fixed split data in scratch, trains the preset 60-step adapter, then measures the same two model arms at evaluation seeds 42, 43 and 44. Set `OUT` to a new directory outside the checkout.

```sh
bash competition/glimmer_archive/run_pipeline.sh --dry-run
bash competition/glimmer_archive/run_pipeline.sh
bash competition/glimmer_archive/eval_entry.sh --output /tmp/glimmer-eval/base.jsonl --seed 42
bash competition/glimmer_archive/eval_entry.sh --output /tmp/glimmer-eval/adapter.jsonl --seed 42 --adapter /path/to/checkpoint-60
```

Run `bash competition/glimmer_archive/run_cpu.sh` to generate temporary fixtures and check the scorer. Run `bash competition/glimmer_archive/rebuild_data.sh /path/to/new/data` to keep the verified data. Generated question data and adapter weights are distributed separately. `DATA_CONTRACT.md` describes the split design.
