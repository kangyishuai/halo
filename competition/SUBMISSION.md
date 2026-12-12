# Archive evidence decisions with Muse Glimmer

Track `ft-meta`. Team lead @kangyishuai. Model `meta-models/Muse-Glimmer-30B`. Public submission branch `codex/halo-ft-glimmer-archive`.

We used Halo to train a 60-step LoRA to read fictional archive dispatches, cite the records that directly support its answer, and decline when the records are incomplete or conflicting. The two-line response lets an application check citations and answers mechanically. The 480 training, 96 development and 192 test examples are synthetic, with separate archive families per split.

On one B200, the base scored **29/192** and the fixed LoRA scored **192/192** on each of three frozen test runs. We used the same template, low reasoning, batch size 8 and a 256-token output cap, with evaluation seeds 42, 43 and 44. The training seed was 42.

The base hit the output cap on 108 examples in the original run. On the separate 512-token development comparison, both arms completed all 96 examples. Exact-format scores were 27→93. Correct answer and citation scores with relaxed formatting were 90→93. On 25 ordinary instruction examples run on A800, strict scores went from 23→19, including six regressions among the 23 examples both arms completed. The adapter is intended for the archive task.

At the 256-token cap, both models finished 84 of the same items. Strict scores there were 29/84 and 84/84. Allowing formatting differences, answer and citation scores were 80/84 and 84/84.

A [separate A800 check](glimmer_archive/transfer-control.json) changed the requested format. Delivery-note tasks rose from 28/32 to 32/32, with four more completed outputs. General checks fell from 28/32 to 23/32. Four losses involved sorting and one involved arithmetic. We kept the original scoring rules.

## Reproduce

Use the final submission checkout for both the base model and the adapter. Both models use the low reasoning setting and greedy decoding with a 256-token cap. Temperature is set to zero and top_p is inactive. The training template uses its default high setting.

From the root of this branch, use one B200 in the Halo image `public.ecr.aws/whitecircle/halo:blackwell-1.3.0`. The first command repeats training. The loop scores the recorded base and published adapter separately, one seed per process.

```bash
python -B competition/reproduce.py train
for arm in base adapter; do
  for seed in 42 43 44; do
    ARM="$arm" SEED="$seed" python -B competition/reproduce.py eval || exit 1
  done
done
```

Each run prints a new output directory. To choose one, set `OUT` to a fresh absolute path outside the checkout for that invocation. Leave `ADAPTER` unset for the pinned downloads. The adapter run verifies both checkpoint files before generation.

A clean checkout produced a new checkpoint with the same three paired scores. The published adapter is the original measured checkpoint. Training-seed variance remains unmeasured.

[Adapter](https://huggingface.co/kang0110/halo-ft-glimmer-archive) · [Synthetic train, development and test data](https://huggingface.co/datasets/kang0110/halo-ft-glimmer-archive/tree/15baef6178aa1a85dbdf39dce304a751fe1dd61b) · [Public writeup](https://huggingface.co/spaces/kang0110/halo-ft-glimmer-archive-halo-final).

## What it builds on

Meta supplied the fixed base model. Halo provides the training runtime and the pinned template. The archive corpus and verification code were written for this entry.

## Platforms used

Modal provided the B200 for the recorded paired development and frozen evaluations. TAI provided one A800 for the ordinary instruction diagnostic. ModelScope supplied the public base weights after digest verification.

Baseten hosted 28 Spark requests to examine whether output budgets affected archive-style answers. On eight matched prompts, completion went from 6/8 to 8/8 and jointly correct answers and citations from 6/8 to 7/8. Both screens used $0.09 in credits. The companion [offline replay](baseten_replay/README.md) uses this project's Halo scorer on the saved responses and separates truncation from a false refusal. The Baseten runs do not measure the Glimmer adapter.

## Acknowledgment

- Rules read and accepted by @kangyishuai, 2026-12-02.
