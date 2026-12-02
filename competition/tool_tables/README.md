# Tool-table data, training hook and local comparison

This directory holds a synthetic tool-use task for Inkling-2-Mini, a local grader that loads no model, a two-step
LoRA training hook, and a base-versus-adapter comparison that uses the checkpoint's official transformers path.
The model reads a catalog of fictional business tables, calls read-only tools for the values, and answers one
integer or `NOT_IN_SCOPE`. The tables are deliberately awkward: three tables in each family share key and value
column names, the same key has a different total in each table, and one table in the catalog may be outside the
session's active set.

The local commands in this page build data, replay tools, check the result, verify the official tokenizer and
renderer, and run the comparison. A CUDA run is available through `run_h200_smoke.sh`; this worktree's CPU
session did not execute it.

## Files

- `pins.py`: the checkpoint revision, template and parser digests, reasoning effort, output cap, turn cap and
  error bounds. The training configs, inference backend and fixtures read these values.
- `tables.py`: the six table families and the three tables in each, generated in memory from a fixed seed.
- `mock_tools.py`: the read-only tools. A request is one JSON object; the tools read only the in-memory store they
  are given.
- `tool_cli.py`: one command that builds a family in memory and runs one request from `--request` or stdin.
- `generator.py`: writes the SFT, GRPO and evaluation JSONL and the manifest. It never puts a table value in a
  prompt.
- `audit.py`: rebuilds each prompt, replays every tool call, and recomputes each answer. It also gates the
  counterfactual pairs and checks split isolation.
- `grading.py`: the exact answer score and the structured sequence score, shared by the Halo environment and the
  comparison loop.
- `halo_env.py`: the `tool_tables` environment for Halo's native tool-use protocol.
- `run_eval.py`: the wrapper that registers `tool_tables` before Halo's environment evaluation.
- `local_inference.py`: the official local path, `AutoProcessor` and `AutoModelForMultimodalLM`, with
  `processor.parse_response`; it verifies the pinned template and parser before generation.
- `cuda_compare.py`: the base/adapter comparison. `plan` loads nothing, `run` executes the free-call loop or the
  gold-trace diagnostic, and `report` joins the two summaries.
- `verify_official_tokenizer.py`: a CPU-only check of the pinned tokenizer, chat template and response parser. It
  loads no weights.
- `sft.yaml`: the one-epoch Inkling-2-Mini LoRA SFT config for `data/sft/train.jsonl`.
- `sft_smoke.yaml`: the two-step LoRA config that saves `checkpoint-2` for the comparison.
- `run_h200_smoke.sh`: one H200 run: two LoRA steps, base comparison, adapter comparison, report.
- `test_mock_tools.py` and `test_compare.py`: CPU fixtures for the tools, data audit, pins, loop and report.
- `data/`: the frozen outputs of `generator.py`, with `manifest.json` holding their SHA-256 digests.

## Pins

| Fact | Value |
|---|---|
| Model | `thinkingmachines/Inkling-2-Mini` |
| Revision | `fcd43a4241eb71e9f56f5f4d4bb125438cc613d9` |
| Chat template SHA-256 | `53a9035f3255945704b5857657cfb00c1165090c0641c4f782a0cbf268cc16dc` |
| Response template SHA-256 | `c9fc065e07a5516a1ffe10ed5c6cb027e86370067ff95d8f5b0f6da73cd8b392` |
| Tool declarations SHA-256 | `8964d2176d65b738ed6e437175e1f915c7be237ced7eecf35dd8d2067be7375a` |
| Reasoning effort | `low` (the official tool-calling example) |
| Decoding | greedy, `max_new_tokens=1024` per assistant turn |
| Training sequence | `4096` tokens, packed; the train split maximum is 1766 tokens |
| Turns / calls | 6 turns, 3 calls per turn, 8192-character tool observation cap |

`local_inference.py` checks both template digests on every load. A changed template, parser or revision stops the
comparison before it writes a score. `verify_official_tokenizer.py` performs the same two checks and replays the
gold assistant turns through `tokenizer.apply_chat_template` and `tokenizer.parse_response` on CPU.

The official references are the [Inkling-2-Mini model card](https://huggingface.co/thinkingmachines/Inkling-2-Mini)
and the [Hugging Face local-inference guide](https://github.com/huggingface/blog/blob/main/inkling2mini.md). The
tool-calling example there uses `reasoning_effort="low"` and `processor.parse_response(output, prefix=...)`.

## Splits and families

| Split | Families | Tables per family | Pairs | Recovery rows | Rows |
|---|---|---|---|---|---|
| train | `bakery`, `bike_shop` | 3 | 240 | 24 | 504 |
| dev | `pharmacy`, `print_shop` | 3 | 48 | 8 | 104 |
| test | `greenhouse`, `tool_library` | 3 | 96 | 12 | 204 |

Each family has 5 keys and 2 rows per key in each table, so one family holds 30 rows. Table names, column names
and family names do not cross a split. The audit fails if they do.

A pair holds two rows with the same system and user turns and the same first tool call. The answer row's hidden
active set holds both required tables; the refusal row omits exactly one. A model that reads the scope with
`list_active_tables` can tell them apart. A model that assumes every catalog table is active answers the refusal
row with a number.

A recovery row makes one deterministic argument mistake before the correct calls: a `read_rows` limit of 0 or 6,
a negative or too-large offset, a string limit, an unknown column, or a key over 48 characters. The tool returns an
error code in the observation, and the trace then corrects it.

## Tools

The model sees three declarations in every row:

- `list_active_tables()` returns the active tables and their columns.
- `sum_values(table, value_column, key_column, key_value)` returns the integer sum over matching rows.
- `read_rows(table, key_column, key_value, limit, offset)` returns one page of rows. `limit` is 1 to 5; `offset` is
  0 to 20.

The standalone request shape is one object:

```json
{"tool": "sum_values", "arguments": {"table": "bakery_tickets", "value_column": "loaf_count", "key_column": "item_code", "key_value": "rye-104"}}
```

The tools return `{"ok": true, "value": ...}` or `{"ok": false, "error": {"code": "...", "message": "..."}}`. The
model-facing observation is the value as text, or `Error: <message>`. The error codes are `invalid_json`,
`invalid_request`, `invalid_arguments`, `unknown_tool`, `unknown_argument`, `missing_argument`, `wrong_type`,
`inactive_table`, `unknown_table`, `unknown_column`, `no_rows`, `range` and `invalid_data`.

`mock_tools.py` imports only `json`, `dataclasses`, `collections.abc` and `typing`. It opens no file, imports no
process or network module, and returns copies of rows. A request over 8192 characters is refused before parsing.
The audit reads the module's AST and fails on any other import or on a call to `open`, `exec`, `eval`, `compile`,
`__import__` or `input`. The tools query only the episode's in-process store; they never read the dataset, a
model file, the network, a command or a permission system. The comparison harness reads model and dataset files to
run them, which is outside the tools' boundary.

Run one request without a model:

```bash
PYTHONPATH=competition python3 -m tool_tables.tool_cli --split train --family bakery \
  --active bakery_tickets bakery_voids \
  --request '{"tool":"sum_values","arguments":{"table":"bakery_tickets","value_column":"loaf_count","key_column":"item_code","key_value":"rye-104"}}'
```

## Halo data contract

The SFT files are JSONL with one row per session:

```json
{"id": "train-00000", "messages": [{"role": "system", "content": "..."}, {"role": "user", "content": "..."}, {"role": "assistant", "content": "", "tool_calls": [{"id": "call_0000", "type": "function", "function": {"name": "list_active_tables", "arguments": "{}"}}]}, {"role": "tool", "tool_call_id": "call_0000", "name": "list_active_tables", "content": "..."}, {"role": "assistant", "content": "..."}], "tools": [{"type": "function", "function": {"name": "...", "description": "...", "parameters": {}}}], "answer": "49", "session": {"split": "train", "family": "bakery", "active_tables": ["bakery_tickets", "bakery_voids", "bakery_batches"]}, "reference": {"kind": "pair", "operation": "net", "required_tables": ["bakery_tickets", "bakery_voids"], "key": "rye-104", "error_codes": []}}
```

Halo SFT reads `messages` and `tools`; `answer`, `session` and `reference` are for the audit and the comparison.
A tool call's `arguments` is the canonical JSON text of the mapping, the OpenAI wire form. The official Inkling
template refuses text arguments and takes the mapping, so Halo's renderer and this comparison both canonicalize
the text before rendering. A tool reply carries the call id and the tool name. The config sets:

```yaml
conversation_field: messages
tools_field: tools
assistant_message_template: "<|message_model|>"
train_on_completions_only: true
```

The GRPO files carry the environment shape instead:

```json
{"id": "test-00001", "prompt": [{"role": "system", "content": "..."}, {"role": "user", "content": "..."}], "answer": "49", "session": "{...}", "reference": "{...}"}
```

`session` and `reference` are canonical JSON text. Pass them through `context_fields`:

```yaml
environment_type: tool_tables
prompt_field: prompt
answer_field: answer
context_fields: [session, reference]
environment_kwargs:
  max_turns: 6
  max_tool_calls_per_turn: 3
```

The `tool_tables` environment builds the store from `session`, exposes only `session["active_tables"]`, and grades
an episode as 0.75 times the exact final answer plus 0.25 times the structured sequence score. `sequence_score` in
`grading.py` requires a scope listing, both required tables, and no inactive table. A refusal scores on the final
answer and on listing the scope without touching a missing table.

## Training on one H200

The full recipe is `sft.yaml`: Inkling-2-Mini at the pinned revision, EP1, LoRA r16 on the text tower's attention,
packed rows, reentrant gradient checkpointing, 504 rows. It follows
`examples/sft/inkling2/inkling2-mini-1gpu-lora.yaml` and adds the conversation and tools fields this dataset uses.

```bash
CUDA_VISIBLE_DEVICES=0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  python3 scripts/training/sft.py competition/tool_tables/sft.yaml
```

The two-step smoke is `sft_smoke.yaml`. It is the runnable training hook for a base/adapter comparison and saves
`checkpoints/tool-tables-inkling2-smoke/checkpoint-2`. It is a plumbing check, not evidence of learning.

```bash
CUDA_VISIBLE_DEVICES=0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  python3 scripts/training/sft.py competition/tool_tables/sft_smoke.yaml
```

`run_h200_smoke.sh` runs the smoke, then evaluates the base and the saved adapter on the same eight test rows and
writes `comparison.json`:

```bash
bash competition/tool_tables/run_h200_smoke.sh
```

The comparison loads the 52.8 GB bf16 model once per side. It requires one H200-class card, transformers 5.24.1,
PEFT and the pinned tokenizer files. Point `HF_HOME` and `HALO_DATA_ROOT` at a verified large volume before the
first download; the checkpoint itself is about 20 GB.

## Comparison modes

`plan` prints the pins, dataset digest and commands without loading a model:

```bash
PYTHONPATH=competition python3 competition/tool_tables/cuda_compare.py plan --limit 8
```

`run --trace free` is the only mode that reports a free-call score. It starts from the system and user turns,
generates every assistant turn, executes the parsed calls against the in-process store, and scores the final
answer and the structured trace:

```bash
PYTHONPATH=competition python3 competition/tool_tables/cuda_compare.py run --trace free --limit 8 \
  --output /tmp/tool-tables-base.jsonl --summary /tmp/tool-tables-base.summary.json
PYTHONPATH=competition python3 competition/tool_tables/cuda_compare.py run --trace free --limit 8 \
  --adapter checkpoints/tool-tables-inkling2-smoke/checkpoint-2 \
  --output /tmp/tool-tables-adapter.jsonl --summary /tmp/tool-tables-adapter.summary.json
PYTHONPATH=competition python3 competition/tool_tables/cuda_compare.py report \
  --base-summary /tmp/tool-tables-base.summary.json \
  --adapter-summary /tmp/tool-tables-adapter.summary.json \
  --output /tmp/tool-tables-comparison.json
```

The report refuses to join a gold-trace summary with a free-call summary, or two runs whose model, revision,
template, parser, dataset or output cap differ.

`run --trace gold --allow-gold-diagnostic` generates only the final answer from the dataset's gold tool trace. The
summary is labelled `gold-trace-final-answer-diagnostic`, sets `free_call_score` to false, and omits the sequence
and objective numbers. It is a diagnostic of the answer half, never a free-call tool score:

```bash
PYTHONPATH=competition python3 competition/tool_tables/cuda_compare.py run --trace gold --allow-gold-diagnostic \
  --limit 8 --output /tmp/tool-tables-gold.jsonl
```

An adapter run records the adapter's file digest beside the model revision, template digest and dataset digest, so
two reports can be matched to the files that produced them.

## Server evaluation (optional)

The same environment can run against an OpenAI-compatible server with native tool calling through Halo's
environment evaluation. This path reports the environment reward and writes trajectories; it is separate from
`cuda_compare` and does not use a gold trace:

```bash
PYTHONPATH=competition:. python3 competition/tool_tables/run_eval.py \
  --env_type tool_tables --dataset competition/tool_tables/data/grpo/test.jsonl --split train \
  --prompt_field prompt --answer_field answer --context_fields session reference \
  --base_url http://localhost:8000/v1 --model <served-model> \
  --max_turns 6 --num_examples 20 --output_path /tmp/tool-tables-eval.json
```

`--split train` is for the single local JSONL. The served model must expose parsed tool calls; a parser that leaves
calls as text scores the answer half only. The local `cuda_compare` path is the one this task wires and pins.

## Verification

The audit, CPU fixtures and lint need no model, GPU or network. Run them from the repository root.

```bash
PYTHONPATH=competition python3 -m tool_tables.audit --data competition/tool_tables/data
PYTHONPATH=competition python3 -m unittest tool_tables.test_mock_tools tool_tables.test_compare -v
ruff check competition/tool_tables
ruff format --check competition/tool_tables
```

Verify the official tokenizer, chat template and response parser, then replay the gold assistant turns through
the same free-call loop on CPU. This needs transformers 5.24.1 and the pinned tokenizer files; it loads no weights
and can run with `--local-files-only` after the files are cached:

```bash
PYTHONPATH=competition python3 competition/tool_tables/verify_official_tokenizer.py --limit 4
```

Its output is labelled `cpu-fixture-gold-replay` and `not_a_model_score`. It proves the template/parser/loop wiring
and checks that every training row fits the 4096-token cap under the pinned tokenizer; it does not prove model
behavior. The plan command loads nothing and prints the exact CUDA commands:

```bash
PYTHONPATH=competition python3 competition/tool_tables/cuda_compare.py plan --limit 8
```

The audit checks these facts:

- Each row's system and user turns match the prompt rebuilt from its scenario.
- Each tool observation matches a replay of the call against the same in-memory store.
- Each final answer matches the answer recomputed from the successful calls.
- Each pair shares its prompt and first call, holds one answer and one refusal, and omits exactly one required table
  on the refusal side.
- The recovery rows exercise at least one range error and one other argument error per split.
- A constant answer, a first-table-only shortcut, or a decoy-table shortcut does not solve the pairs.
- Table names, column names and families do not cross train, dev and test.
- The SFT, GRPO and evaluation files agree row for row, and their SHA-256 digests match `manifest.json`.
- The tools import no file, process or network module.

The audit does not trust the `answer` field. It replays the tools and recomputes the integer from the successful
`sum_values` observations.

## What is not run here

This worktree's CPU session ran the audit, the unit fixtures, the linter and the official-tokenizer fixture. It did
not run the SFT, the 52.8 GB model, a CUDA comparison or a vLLM server. Until `run_h200_smoke.sh` has produced
base and adapter free-call summaries, any gold-trace number from this directory is a final-answer diagnostic and
must not be quoted as a free-call score.

Remaining main task:

1. Run the two-step LoRA and the free-call base/adapter comparison on one H200.
2. Record the summaries, the trajectories and the adapter digest in the submission evidence.
3. If the free-call loop exposes a parser or template mismatch, fix it before using any score; do not fall back to
   the gold-trace diagnostic as a substitute.

## Limits

- The tables are fictional and small. The task tests scope reading, table selection and argument handling; it is
  not a business benchmark and does not measure general tool use.
- The counterfactual pair is the only paired gate. The gold diagnostic tests the answer half without ever emitting a
  structured call; use `--trace free` for the call half.
- The recovery rows cover one error per row. A model is not scored on recovering from an error it did not make.
- The test split is frozen. Tune on dev, and read test once after training.
- The two-step smoke is a plumbing check. A flat base/adapter delta there is expected; it is not a training result.
