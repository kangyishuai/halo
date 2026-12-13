# Nemotron evidence-aware table answers

- Track: ft-nemotron
- Model: nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16
- Team lead: @kangyishuai
- Public branch: `codex/halo-ft-nemotron-evidence`

## What changed

One 60-step LoRA run used paired synthetic table questions to teach the model
to answer when the selected records support the answer and refuse when they do
not. Training seed and data seed were both 20261210, verified against the
original H200 recipe. The raw test checks the answer and its evidence jointly.

## Result

Three H200 greedy evaluation runs on the same held-out 192 rows gave identical
predictions on both arms. Jointly correct outputs rose from **66/192** to
**159/192**, including **3/96** to **93/96** correct refusals when evidence was
insufficient. False refusals on answerable rows were 0/96 and 1/96. Each seed
passed 39 verification checks. See [receipt summary](results/ft-nemotron/h200-evidence.json).

The [Treasury transfer sample](results/ft-nemotron/treasury-transfer.md)
also checks whether the answer and refusal behavior transfers to real public reports.

## Reproduce and limits

Use the final submission checkout for both the base model and the adapter. For both models the replay script disables thinking, uses BF16 and SDPA, and limits inputs to 2,048 tokens and outputs to 64 new tokens. Greedy decoding keeps temperature and top_p inactive. Use the replay command below to retain these settings.

From the root of this branch, use one H200 in the Halo image `public.ecr.aws/whitecircle/halo:hopper-1.3.0`. The first command repeats training. The loop scores the recorded base and published adapter separately, one seed per process.

```bash
python -B competition/reproduce.py train
for arm in base adapter; do
  for seed in 20261210 20261211 20261212; do
    ARM="$arm" SEED="$seed" python -B competition/reproduce.py eval || exit 1
  done
done
```

Each run prints a new output directory. To choose one, set `OUT` to a fresh absolute path outside the checkout for that invocation. Leave `ADAPTER` unset for the pinned downloads. The adapter run verifies both checkpoint files before generation.

[Replay details](evidence_qa/RUNBOOK.md).
The fixed artifact URLs are in the submission manifest. The benchmark covers a synthetic task.
The 192 rows form 96 pairs. Each of the three seeds replays the same checkpoint with greedy decoding.

## Platforms used

Modal hosted the single H200 training job that produced the evaluated adapter. Hugging Face Jobs hosted H200 evaluation.

## Acknowledgment

- Rules read and accepted by: @kangyishuai, 2026-12-02
