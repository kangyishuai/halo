# Nemotron evidence-aware table answers

- Track: ft-nemotron
- Model: nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16
- Team lead: @kangyishuai
- Planned public branch: `codex/halo-ft-nemotron-evidence`
- Partner platform: Modal for training. Hugging Face Jobs for evaluation.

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

From the root of this branch, use one H200 in the specified Halo image. The first command repeats training. The loop scores the recorded base and published adapter separately, one seed per process.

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
Public artifact links are pending. The benchmark covers a synthetic task.
The three evaluation seeds use the same checkpoint.

## Acknowledgment

- Rules read and accepted by: @kangyishuai, 2026-12-02
