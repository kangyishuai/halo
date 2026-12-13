# Qwen scope-aware table answers

When someone selects tables for a question, the assistant should answer using those tables and decline if it needs an excluded one. We trained one Qwen3-4B-Instruct-2507 LoRA for 60 steps to follow that rule. Every table and value is synthetic.

## Frozen H100 test

A pair has identical tables and questions with two different scope selections. Both answers must be correct. We used one fixed seed-42 checkpoint with evaluation seeds 42, 43 and 44 on H100. Greedy decoding gave the same counts in each replay.

| Measure | Base | R2 LoRA |
| --- | ---: | ---: |
| Fully correct pairs | 0/96 | 46/96 |
| Answerable rows correct | 5/96 | 47/96 |
| Refusals correct | 0/96 | 95/96 |

Training and test share no table scene or nonempty table. Qwen and GPT-OSS share this exact test. Of the 49 missed answerable rows, five were false refusals and 44 were other errors. On separate development questions with a deterministic access check and calculator, the original model scored 237/240 and R2 scored 235/240. That comparison measures the whole pipeline. The main test scores direct model responses.

## Platforms used

[The evidence index](scope_qa/partner_sources.json) maps each platform to its role and the files a reviewer can check.

- **Firecrawl** fetched public field definitions for synthetic Census and electricity tasks. Adding the Census dictionary increased correct outputs from 3 to 10 out of 12 with the same model. Census JSON supplied the same definitions and gave identical prompts. The gain measures the field dictionary. The replay bundle recomputes the paired result offline.
- **OpenRouter** hosted two auxiliary judge rounds of 48 requests each, using fictional outputs. On 47 comparable items, agreement on the detailed labels rose from 22 to 28. Agreement on pass or fail fell from 47 to 45. Rules therefore remain the primary scorer. The two rounds used $0.06522 in provider credits.
- **White Circle** supplied saved tool-trace rewards for a separate paired experiment from the primary R2 checkpoint. The assisted arm reduced reads from nine to six on 12 new fictional cases and retained all six necessary reads. Both arms answered nine questions correctly. The separate training experiment used $0.24 in White Circle credits. The main scope benchmark uses the original R2 adapter.
- **Modal** hosted the fixed-checkpoint H100 replay. Its measured billing increase was $0.34.

- **Nebius Token Factory through OpenRouter** generated six accepted fictional input sets for 12 supplementary Qwen coverage cases. The four calls used $0.00571170 in OpenRouter competition credit with provider fallback disabled. The supplementary cases did not change the frozen benchmark score or training material.

Of [four calls pinned to Nebius](partner_evidence/nebius/routing.json), one supplied all six fictional scenarios. We wrote the expected answers and compared the base model and adapter locally on 12 prompts. Exact matches rose from 0 to 12. This tests the adapter on those prompts. It does not isolate the effect of the provider.

All four requests were restricted to the Nebius provider with provider fallback disabled. OpenRouter competition credits, not direct Nebius credits, covered $0.00571170. One accepted response seeded 12 local evaluation cases. The accompanying writeup links the redacted provider-attributed receipts.

## Reproduce

Use the final submission checkout for both the base model and the adapter. Both models use the same chat template, greedy decoding and a 32-token output cap. Temperature and top_p are inactive. The three seeds replay one fixed checkpoint.

From the root of this branch, use one H100 in the Halo image `public.ecr.aws/whitecircle/halo:hopper-1.3.0`. The first command repeats training. The loop scores the recorded base and published adapter separately, one seed per process.

```bash
python -B competition/reproduce.py train
for arm in base adapter; do
  for seed in 42 43 44; do
    ARM="$arm" SEED="$seed" python -B competition/reproduce.py eval || exit 1
  done
done
```

Each run prints a new output directory. To choose one, set `OUT` to a fresh absolute path outside the checkout for that invocation. Leave `ADAPTER` unset for the pinned downloads. The adapter run verifies both checkpoint files before generation.

The loader regenerates the 192 frozen rows and checks their SHA-256. The tuned arm checks the adapter bytes before inference. Team lead @kangyishuai. [Pinned Qwen base model and Apache-2.0 license](https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507/tree/cdbee75f17c01a7cc42f958dc650907174af0554)

The public branch is codex/halo-ft-hf-verified. The release includes [the H100 receipt](scope_qa/H100-REPLAY.json), [the Firecrawl replay](partner_evidence/firecrawl/README.md) and [the OpenRouter audit](partner_evidence/openrouter/README.md). The fixed artifact URLs are in the submission manifest.

## Acknowledgment

- Rules read and accepted by: @kangyishuai, 2026-12-02
