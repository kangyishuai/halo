# Evidence-scope checks with Inkling 2 Mini

- Track: `ft-inkling`
- Model: `thinkingmachines/Inkling-2-Mini`
- Team lead: @kangyishuai
- Public branch: `submission/ft-inkling-citation-scope`

## Method

A source about a neighboring month can look like evidence for the requested month. We ran 48 Halo SFT steps on 96 answerable and unanswerable SQuAD 2.0 examples. The evaluation adapter keeps the trained rank-16 attention tensors and uses LoRA alpha 24.

## Result

On one H200, every one of three greedy decoding reruns passed 19/20 strict evidence checks with the adapter and 14/20 with the base. Complete evidence held at 10/10, missing evidence improved from 4/10 to 9/10, and generic short answers held at 7/8. We used one training seed and three evaluation seeds.

## Reproduce

Use the final submission checkout for both the base model and the adapter. Both models start the answer with the same opening brace and decode greedily until a JSON object parses or 128 new tokens are generated. The general controls use a 24-token cap. Temperature and top_p are inactive. The base run disables the loaded adapter. The candidate enables the same trained weights with LoRA alpha reduced from 32 to 24.

From the root of this branch, use one H200 in the Halo image `public.ecr.aws/whitecircle/halo:hopper-1.3.0`. The first command repeats training with [the 48-step recipe](citation_scope/recipe.yaml). The [evaluation lock](citation_scope/eval-lock.json) identifies the fixed inputs and seeds. The loop scores the recorded base and published adapter separately, one seed per process.

```bash
python -B competition/reproduce.py train
for arm in base adapter; do
  for seed in 42 43 44; do
    ARM="$arm" SEED="$seed" python -B competition/reproduce.py eval || exit 1
  done
done
```

Each run prints a new output directory. To choose one, set `OUT` to a fresh absolute path outside the checkout for that invocation. Leave `ADAPTER` unset for the pinned downloads. Both modes load the same verified checkpoint. The base disables its adapter, matching the original protocol.

The three reruns took about 10 minutes including application startup. The training recipe, pinned Halo source checkout and input reconstruction command are under `competition/citation_scope`.

## Platforms used

Modal hosted 48 H200 training steps on 96 examples and the paired evaluations. The trainer reported 113.9 seconds. The 9.73-minute measurement covers application startup and three evaluation replays. We did not measure the complete training command.

## Sources and scope

The adapter builds on Inkling 2 Mini and SQuAD 2.0. Census and BTS documents supply the evaluation evidence. Six of the groups share one Census release pair.

## Acknowledgment

- Rules read and accepted by: @kangyishuai, 2026-12-02
