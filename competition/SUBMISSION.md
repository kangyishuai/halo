# Evidence-scope checks with Inkling 2 Mini

- Track: `ft-inkling`
- Model: `thinkingmachines/Inkling-2-Mini`
- Team lead: @kangyishuai
- Planned public branch: `submission/ft-inkling-citation-scope`

## Method

A source about a neighboring month can look like evidence for the requested month. We ran 48 Halo SFT steps on 96 answerable and unanswerable SQuAD 2.0 examples. The evaluation adapter keeps the trained rank-16 attention tensors and uses LoRA alpha 24.

## Result

On one H200, every one of three greedy decoding reruns passed 19/20 strict evidence checks with the adapter and 14/20 with the base. Complete evidence held at 10/10, missing evidence improved from 4/10 to 9/10, and generic short answers held at 7/8. We used one training seed and three evaluation seeds.

## Reproduce

```bash
python competition/citation_scope/run_eval.py --eval kang0110/halo-ft-inkling-citation-eval@266f9b365650fbcb477a06a58a196fe6cdcd4a1f --adapter kang0110/halo-ft-inkling-citation-verified@dbe307871da6affd0ef66fe757252774c71e50c7 --output /tmp/halo-inkling-citation-eval
```

The three reruns took about 10 minutes including application startup. The training recipe, pinned Halo source checkout and input reconstruction command are under `competition/citation_scope`.

## Sources and scope

The adapter builds on Inkling 2 Mini and SQuAD 2.0. Census and BTS documents supply the evaluation evidence. Six of the groups share one Census release pair. Modal provided the H200 for training and evaluation.

## Acknowledgment

- Rules read and accepted by: @kangyishuai, 2026-12-02
