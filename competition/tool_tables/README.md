# Tool-table data and local grader

This directory holds a synthetic tool-use task for Inkling-2-Mini and a local grader that does not load a
model. The model reads a catalog of fictional business tables, calls read-only tools for the values, and
answers one integer or `NOT_IN_SCOPE`. The tables are deliberately awkward. Three tables in each family
share key and value column names, the same key has a different total in each table, and one table in the
catalog may be outside the session's active set.

Nothing here contacts a service, reads a credential, or runs a model. The local commands in this page only
build data, replay tools and check the result.

## Files

- `tables.py`: the six table families and the three tables in each, generated in memory from a fixed seed.
- `mock_tools.py`: the read-only tools. A request is one JSON object; the tools read only the in-memory
  store they are given.
- `tool_cli.py`: one command that builds a family in memory and runs one request from `--request` or stdin.
- `generator.py`: writes the SFT, GRPO and evaluation JSONL and the manifest. It never puts a table value
  in a prompt.
- `audit.py`: rebuilds each prompt, replays every tool call, and recomputes each answer. It also gates the
  counterfactual pairs and checks split isolation.
- `test_mock_tools.py`: local tests for the tools, the generator and the audit.
- `grading.py`: the exact answer score and the structured sequence score, shared by the Halo environment
  and the comparison hook.
- `halo_env.py`: the `tool_tables` environment for Halo's native tool-use protocol.
- `run_eval.py`: the wrapper that registers `tool_tables` before Halo's environment evaluation.
- `cuda_compare.py`: a one-GPU final-answer comparison for a base model and an optional PEFT adapter.
- `sft.yaml`: the Inkling-2-Mini LoRA SFT config that consumes `data/sft/train.jsonl`.
- `data/`: the frozen outputs of `generator.py`, with `manifest.json` holding their SHA-256 digests.

## Splits and families

| Split | Families | Tables per family | Pairs | Recovery rows | Rows |
|---|---|---|---|---|---|
| train | `bakery`, `bike_shop` | 3 | 240 | 24 | 504 |
| dev | `pharmacy`, `print_shop` | 3 | 48 | 8 | 104 |
| test | `greenhouse`, `tool_library` | 3 | 96 | 12 | 204 |

Each family has 5 keys and 2 rows per key in each table, so one family holds 30 rows. Table names, column
names and family names do not cross a split. The audit fails if they do.

A pair holds two rows with the same system and user turns and the same first tool call. The answer row's
hidden active set holds both required tables; the refusal row omits exactly one. A model that reads the
scope with `list_active_tables` can tell them apart. A model that assumes every catalog table is active
answers the refusal row with a number.

A recovery row makes one deterministic argument mistake before the correct calls. The mistake is a
`read_rows` limit of 0 or 6, a negative or too-large offset, a string limit, an unknown column, or a key
over 48 characters. The tool returns an error code in the observation, and the trace then corrects it.

## Tools

The model sees three declarations in every row:

- `list_active_tables()` returns the active tables and their columns.
- `sum_values(table, value_column, key_column, key_value)` returns the integer sum over matching rows.
- `read_rows(table, key_column, key_value, limit, offset)` returns one page of rows. `limit` is 1 to 5;
  `offset` is 0 to 20.

The standalone request shape is one object:

```json
{"tool": "sum_values", "arguments": {"table": "bakery_tickets", "value_column": "loaf_count", "key_column": "item_code", "key_value": "rye-104"}}
```

The tools return `{"ok": true, "value": ...}` or `{"ok": false, "error": {"code": "...", "message": "..."}}`.
The model-facing observation is the value as text, or `Error: <message>`. The error codes are
`invalid_json`, `invalid_request`, `invalid_arguments`, `unknown_tool`, `unknown_argument`,
`missing_argument`, `wrong_type`, `inactive_table`, `unknown_table`, `unknown_column`, `no_rows`, `range`
and `invalid_data`.

`mock_tools.py` imports only `json`, `dataclasses`, `collections.abc` and `typing`. It opens no file,
imports no process or network module, and returns copies of rows. A request over 8192 characters is
refused before parsing. The audit reads the module's AST and fails on any other import or on a call to
`open`, `exec`, `eval`, `compile`, `__import__` or `input`.

Run one request without a model:

```bash
PYTHONPATH=competition python3 -m tool_tables.tool_cli --split train --family bakery   --active bakery_tickets bakery_voids   --request '{"tool":"sum_values","arguments":{"table":"bakery_tickets","value_column":"loaf_count","key_column":"item_code","key_value":"rye-104"}}'
```

## Halo data contract

The SFT files are JSONL with one row per session:

```json
{"id": "train-00000", "messages": [{"role": "system", "content": "..."}, {"role": "user", "content": "..."}, {"role": "assistant", "content": "", "tool_calls": [{"id": "call_0000", "type": "function", "function": {"name": "list_active_tables", "arguments": "{}"}}]}, {"role": "tool", "tool_call_id": "call_0000", "name": "list_active_tables", "content": "..."}, {"role": "assistant", "content": "..."}], "tools": [{"type": "function", "function": {"name": "...", "description": "...", "parameters": {}}}], "answer": "49", "session": {"split": "train", "family": "bakery", "active_tables": ["bakery_tickets", "bakery_voids", "bakery_batches"]}, "reference": {"kind": "pair", "operation": "net", "required_tables": ["bakery_tickets", "bakery_voids"], "key": "rye-104", "error_codes": []}}
```

Halo SFT reads `messages` and `tools`; `answer`, `session` and `reference` are for the audit and the
evaluation. A tool call's `arguments` is the canonical JSON text of the mapping, the OpenAI wire form. A
tool reply carries the call id and the tool name. The config sets:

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

The `tool_tables` environment builds the store from `session`, exposes only `session["active_tables"]`, and
grades an episode as 0.75 times the exact final answer plus 0.25 times the structured sequence score.
`sequence_score` in `grading.py` requires a scope listing, both required tables, and no inactive table.
A refusal scores on the final answer and on listing the scope without touching a missing table.

## Local commands

Generate the data again. The seed is fixed, so the files and the manifest come back byte for byte.

```bash
PYTHONPATH=competition python3 -m tool_tables.generator
```

Run the independent audit. It must print `"ok": true` and exit 0.

```bash
PYTHONPATH=competition python3 -m tool_tables.audit --data competition/tool_tables/data
```

Run the local tests and lint.

```bash
PYTHONPATH=competition python3 -m unittest tool_tables.test_mock_tools -v
ruff check competition/tool_tables
ruff format --check competition/tool_tables
```

The audit checks these facts:

- Each row's system and user turns match the prompt rebuilt from its scenario.
- Each tool observation matches a replay of the call against the same in-memory store.
- Each final answer matches the answer recomputed from the successful calls.
- Each pair shares its prompt and first call, holds one answer and one refusal, and omits exactly one
  required table on the refusal side.
- The recovery rows exercise at least one range error and one other argument error per split.
- A constant answer, a first-table-only shortcut, or a decoy-table shortcut does not solve the pairs.
- Table names, column names and families do not cross train, dev and test.
- The SFT, GRPO and evaluation files agree row for row, and their SHA-256 digests match `manifest.json`.

The audit does not trust the `answer` field. It replays the tools and recomputes the integer from the
successful `sum_values` observations.

## Train on one H200

The config uses the one-GPU Inkling-2-Mini shape from `examples/sft/inkling2`: EP1, LoRA on the text
tower's attention, packed rows, and reentrant gradient checkpointing. This task did not run it.

```bash
python scripts/training/sft.py competition/tool_tables/sft.yaml --output_dir=/tmp/tool-tables-inkling2
```

The train split holds 504 rows; `test_size: 0.02` leaves 494 for training and 10 for the trainer's own
small held-out split. The tool-table test file is separate and stays out of checkpoint selection.

## Evaluation

The full structured loop needs a served model with native tool calling. Launch that server with the
Inkling 2 vLLM tag and its tool-call parser, then run Halo's environment evaluation through the wrapper:

```bash
PYTHONPATH=competition:. python competition/tool_tables/run_eval.py \
  --env_type tool_tables --dataset competition/tool_tables/data/grpo/test.jsonl --split train \
  --prompt_field prompt --answer_field answer --context_fields session reference \
  --base_url http://localhost:8000/v1 --model <served-model> \
  --max_turns 6 --num_examples 20 --output_path /tmp/tool-tables-eval.json
```

`--split train` is for the single local JSONL; a Hub dataset with a test split uses its own split name.
The eval prints the environment's reward, and `--save_trajectories` writes the calls and observations for
review.

For a small base-versus-adapter comparison that does not need a server, `cuda_compare.py` renders each
test row's system and user turns plus its gold tool trace and generates only the final answer. This tests
the answer half on one CUDA device; it does not test call generation.

```bash
PYTHONPATH=competition python3 competition/tool_tables/cuda_compare.py --limit 8
PYTHONPATH=competition python3 competition/tool_tables/cuda_compare.py --run --limit 8 \
  --adapter /path/to/checkpoint
```

The first command prints the plan and loads nothing. The second loads `thinkingmachines/Inkling-2-Mini`
with bfloat16 on GPU 0, optionally attaches the PEFT adapter, and writes one prediction per row plus a
summary with answer accuracy, per-label counts and both-halves pair accuracy. It does not run in this
task.

## Limits

- The tables are fictional and small. The task tests scope reading, table selection and argument
  handling; it is not a business benchmark and does not measure general tool use.
- The counterfactual pair is the only paired gate. A model can score the answer half with the gold trace
  in `cuda_compare.py` without ever emitting a structured call; use `run_eval.py` for the call half.
- The recovery rows cover one error per row. A model is not scored on recovering from an error it did not
  make.
- The test split is frozen. Tune on dev, and read test once after training.
- No checkpoint, adapter score or model run is reported here. The only numbers in this page are counts
  from the generated data and the audit.
