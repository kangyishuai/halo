# Qwen scope-aware table answers

When someone selects tables for a question, the assistant should answer using those tables and decline if it needs an excluded one. We trained one Qwen3-4B-Instruct-2507 LoRA for 60 steps to follow that rule. Every table and value is synthetic.

## Frozen H100 test

A pair has identical tables and questions with two different scope selections. Both answers must be correct. We used one fixed seed-42 checkpoint with evaluation seeds 42, 43 and 44 on H100. Greedy decoding gave the same counts in each replay.

| Measure | Base | R2 LoRA |
| --- | ---: | ---: |
| Fully correct pairs | 0/96 | 46/96 |
| Answerable rows correct | 5/96 | 47/96 |
| Refusals correct | 0/96 | 95/96 |

Training and test share no table scene or nonempty table. Qwen and GPT-OSS share this exact test. The adapter still missed more than half of the answerable rows. On separate development questions with a deterministic access check and calculator, the original model scored 237/240 and R2 scored 235/240. That comparison measures the whole pipeline. The main test scores direct model responses.

## Platforms used

- **Firecrawl** fetched public field definitions for synthetic Census and electricity tasks. Adding the Census dictionary increased correct outputs from 3 to 10 out of 12 with the same model. Census JSON supplied the same definitions and gave identical prompts. The gain measures the field dictionary. The replay bundle recomputes the paired result offline.
- **OpenRouter** hosted two auxiliary judge rounds of 48 requests each, using fictional outputs. On 47 comparable items, agreement on the detailed labels rose from 22 to 28. Agreement on pass or fail fell from 47 to 45. Rules therefore remain the primary scorer. The two rounds used $0.06522 in provider credits.
- **White Circle** supplied saved tool-trace rewards for a separate paired experiment from the primary R2 checkpoint. The assisted arm reduced reads from nine to six on 12 new fictional cases and retained all six necessary reads. Both arms answered nine questions correctly. The main scope benchmark uses the original R2 adapter.
- **Modal** hosted the fixed-checkpoint H100 replay. Its measured billing increase was $0.34.

- **Nebius Token Factory through OpenRouter** generated six accepted fictional input sets for 12 supplementary Qwen coverage cases. The four provider calls used $0.00571170 in OpenRouter competition credit. The supplementary cases did not change the frozen benchmark score or training material.

## Reproduce

Run both arms on one H100 in the official Halo Hopper image. Leave ADAPTER unset for the base. To reproduce the tuned arm, supply the verified local adapter or an immutable public model URL. Use evaluation seeds 42, 43 and 44 and a new output directory per run.

```bash
python competition/scope_qa/replay_fixed.py --adapter "${ADAPTER:-}" --seed "$SEED" --out "$OUT"
```

The loader regenerates the 192 frozen rows and checks their SHA-256. The tuned arm checks the adapter bytes before inference. Team lead @kangyishuai. [Pinned Qwen base model and Apache-2.0 license](https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507/tree/cdbee75f17c01a7cc42f958dc650907174af0554)

The planned public branch is codex/halo-ft-hf-verified. The release includes [the H100 receipt](scope_qa/H100-REPLAY.json), [the Firecrawl replay](partner_evidence/firecrawl/README.md) and [the OpenRouter audit](partner_evidence/openrouter/README.md). Publication and asset URLs await approval.

## Acknowledgment

- Rules read and accepted by: @kangyishuai, 2026-12-02
