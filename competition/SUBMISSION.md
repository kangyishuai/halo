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

Use `bash competition/evidence_qa/reproduce.sh train` to regenerate the fixed
training split and run the original recipe. On the public Halo image use
`bash competition/evidence_qa/reproduce.sh score` with `SEED` and `OUT` set for
each registered run. An unset adapter selects the base model. Set `ADAPTER`
to the saved local adapter, or set `ADAPTER_REPO` and `ADAPTER_REVISION` for
the pinned public artifact. [Replay details](evidence_qa/RUNBOOK.md).
Public artifact links are pending. The benchmark covers a synthetic task.
The three evaluation seeds use the same checkpoint.

## Acknowledgment

- Rules read and accepted by: @kangyishuai, 2026-12-02
