"""CPU-only verification of the pinned official tokenizer, chat template and response parser.

This loads no weights and imports no torch. It verifies the two pinned digests, replays each selected row's gold
assistant turns through the tokenizer's own template and ``parse_response``, and runs the result through the same
free-call loop the CUDA comparison uses. The replay is a fixture, not a model score: every assistant turn is taken
from the dataset, so the summary is labelled ``cpu-fixture-gold-replay`` and never reported as a free-call result.

Run it on the Halo image, or in any environment with transformers 5.24.1 and the pinned tokenizer files:

    PYTHONPATH=competition python3 competition/tool_tables/verify_official_tokenizer.py --limit 4
    PYTHONPATH=competition python3 competition/tool_tables/verify_official_tokenizer.py --limit 4 --local-files-only
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from tool_tables import cuda_compare
from tool_tables.local_inference import (
    AssistantTurn,
    InferenceError,
    assistant_turn_from_parsed,
    normalize_tool_arguments,
    response_template_sha256,
    sha256_text,
)
from tool_tables.pins import (
    CHAT_TEMPLATE_SHA256,
    EVAL_DATASET,
    MAX_NEW_TOKENS,
    MAX_SEQUENCE_TOKENS,
    MODEL_ID,
    MODEL_REVISION,
    REASONING_EFFORT,
    RESPONSE_TEMPLATE_SHA256,
    TRAIN_DATASET,
)


class GoldReplayBackend:
    """Feed the next gold assistant turn through the official template and parser, then let the loop run its tools."""

    template_sha256 = CHAT_TEMPLATE_SHA256

    def __init__(self, tokenizer: Any, row: dict[str, Any]) -> None:
        self._tokenizer = tokenizer
        self._row = row
        self._assistant_messages = [message for message in row["messages"] if message.get("role") == "assistant"]
        self._index = 0

    def complete(self, messages: Sequence[dict[str, Any]], tools: Sequence[dict[str, Any]]) -> AssistantTurn:
        if self._index >= len(self._assistant_messages):
            raise InferenceError(f"the fixture ran out of gold assistant turns for row {self._row.get('id')!r}")
        gold = self._assistant_messages[self._index]
        self._index += 1
        prompt = self._tokenizer.apply_chat_template(
            normalize_tool_arguments(messages),
            tools=list(tools),
            tokenize=False,
            add_generation_prompt=True,
            reasoning_effort=REASONING_EFFORT,
        )
        full = self._tokenizer.apply_chat_template(
            normalize_tool_arguments([*messages, gold]),
            tools=list(tools),
            tokenize=False,
            add_generation_prompt=True,
            reasoning_effort=REASONING_EFFORT,
        )
        if not full.startswith(prompt):
            raise InferenceError(
                "the fixture's full render does not extend its prompt render; the template writes state that a "
                "turn append changes"
            )
        output_text = full[len(prompt) :]
        prefix = self._tokenizer(prompt, add_special_tokens=False)["input_ids"]
        output_ids = self._tokenizer(output_text, add_special_tokens=False)["input_ids"]
        parsed = self._tokenizer.parse_response(output_ids, prefix=prefix, tools=list(tools))
        return assistant_turn_from_parsed(parsed, output_text, False)

    def provenance(self) -> dict[str, Any]:
        return {
            "model": MODEL_ID,
            "revision": MODEL_REVISION,
            "side": "cpu-fixture-gold-replay",
            "adapter": None,
            "adapter_sha256": None,
            "template_sha256": self.template_sha256,
            "response_template_sha256": RESPONSE_TEMPLATE_SHA256,
            "reasoning_effort": REASONING_EFFORT,
            "max_new_tokens": MAX_NEW_TOKENS,
            "device": "cpu",
            "dtype": "tokenizer-only",
        }

    def close(self) -> None:
        return None


def _verify_tokenizer(tokenizer: Any) -> None:
    template = getattr(tokenizer, "chat_template", None)
    if not isinstance(template, str):
        raise InferenceError("the tokenizer exposes no single chat template")
    actual = sha256_text(template)
    if actual != CHAT_TEMPLATE_SHA256:
        raise InferenceError(
            f"the tokenizer's chat template hashes to {actual}, not the pinned {CHAT_TEMPLATE_SHA256}; load the "
            f"tokenizer at {MODEL_ID}@{MODEL_REVISION}"
        )
    actual_response = response_template_sha256(tokenizer)
    if actual_response != RESPONSE_TEMPLATE_SHA256:
        raise InferenceError(
            f"the tokenizer's response template hashes to {actual_response}, not the pinned "
            f"{RESPONSE_TEMPLATE_SHA256}; the parser would read a different wire format"
        )


def _train_token_check(tokenizer: Any, path: Path) -> dict[str, Any]:
    """The longest full training row under the pinned template and the config's 4096-token cap."""
    rows = cuda_compare.load_jsonl(path)
    lengths = []
    for row in rows:
        rendered = tokenizer.apply_chat_template(
            normalize_tool_arguments(row["messages"]),
            tools=row["tools"],
            tokenize=False,
            add_generation_prompt=False,
            reasoning_effort=REASONING_EFFORT,
        )
        lengths.append(len(tokenizer(rendered, add_special_tokens=False)["input_ids"]))
    return {
        "rows": len(rows),
        "max_tokens": max(lengths) if lengths else 0,
        "max_length": MAX_SEQUENCE_TOKENS,
        "rows_over_max": sum(1 for length in lengths if length > MAX_SEQUENCE_TOKENS),
    }


def _run(args: argparse.Namespace) -> dict[str, Any]:
    try:
        from transformers import AutoTokenizer  # noqa: PLC0415
    except ImportError as error:
        raise InferenceError(
            "verify_official_tokenizer needs transformers 5.24.1; run it on the Halo image or install the pinned "
            "transformers into the current environment"
        ) from error
    source = str(args.tokenizer_path) if args.tokenizer_path is not None else MODEL_ID
    tokenizer = AutoTokenizer.from_pretrained(
        source,
        revision=MODEL_REVISION,
        local_files_only=args.local_files_only,
    )
    _verify_tokenizer(tokenizer)
    rows = cuda_compare.load_jsonl(args.dataset)[: args.limit]
    if not rows:
        raise InferenceError(f"{args.dataset} has no rows")
    train_check = _train_token_check(tokenizer, args.train_data)
    results = []
    for row in rows:
        results.append(cuda_compare.run_rows([row], GoldReplayBackend(tokenizer, row), trace="free")[0])
    objective_exact = sum(1 for result in results if result.get("objective") == 1.0)
    summary = cuda_compare.summarize(
        results,
        metric_scope="cpu-fixture-gold-replay",
        diagnostic=True,
        provenance=GoldReplayBackend(tokenizer, rows[0]).provenance(),
        dataset=args.dataset,
        limit=len(rows),
    )
    return {
        "ok": objective_exact == len(results) and not summary["error_rows"] and train_check["rows_over_max"] == 0,
        "fixture_scope": "cpu-fixture-gold-replay",
        "not_a_model_score": True,
        "template_sha256": CHAT_TEMPLATE_SHA256,
        "response_template_sha256": RESPONSE_TEMPLATE_SHA256,
        "rows": len(results),
        "answer_accuracy": summary["answer_accuracy"],
        "objective_exact": objective_exact,
        "tool_calls": summary["tool_calls"],
        "tool_errors": summary["tool_errors"],
        "errors": summary["errors"],
        "train_tokens": train_check,
        "note": (
            "Each assistant turn is the dataset's gold turn, rendered and parsed by the official tokenizer. This "
            "proves the template/parser/loop wiring on CPU; it is not a model score."
        ),
    }


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=EVAL_DATASET)
    parser.add_argument("--train-data", type=Path, default=TRAIN_DATASET)
    parser.add_argument("--limit", type=int, default=4)
    parser.add_argument("--tokenizer-path", type=Path, default=None)
    parser.add_argument("--local-files-only", action="store_true")
    args = parser.parse_args(sys.argv[1:] if argv is None else argv)
    if args.limit < 1:
        parser.error("--limit must be positive")
    try:
        payload = _run(args)
    except InferenceError as error:
        parser.error(str(error))
    sys.stdout.write(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    if not payload["ok"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
