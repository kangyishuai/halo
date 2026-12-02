"""Official Inkling-2-Mini local inference and tool-call parsing.

The text path is the one the model card documents: the checkpoint's chat template renders the conversation, the
model generates greedily, and ``parse_response`` returns the assistant message with its reasoning, its final text
or its OpenAI-shaped tool calls. The pins in ``pins.py`` are checked on every load; a changed revision, template,
parser template or argument shape stops the run before a score is written.
"""

from __future__ import annotations

import gc
import hashlib
import importlib.metadata
import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

from .pins import (
    CHAT_TEMPLATE_SHA256,
    MAX_NEW_TOKENS,
    MAX_TOOL_RESULT_CHARS,
    MODEL_ID,
    MODEL_REVISION,
    REASONING_EFFORT,
    RESPONSE_TEMPLATE_SHA256,
)


class InferenceError(RuntimeError):
    """A load, render, generate or parse fact that would make two summaries incomparable."""


@dataclass(frozen=True)
class ToolCall:
    """One call the parser read; ``arguments`` is a mapping or the raw text it could not parse."""

    name: str
    arguments: Any
    id: str = ""


@dataclass(frozen=True)
class AssistantTurn:
    """One generated assistant message, already parsed by the checkpoint's own response template."""

    content: str | None
    reasoning: str | None
    tool_calls: tuple[ToolCall, ...]
    raw_text: str
    hit_output_cap: bool


class Backend(Protocol):
    template_sha256: str

    def complete(self, messages: Sequence[dict[str, Any]], tools: Sequence[dict[str, Any]]) -> AssistantTurn: ...

    def provenance(self) -> dict[str, Any]: ...

    def close(self) -> None: ...


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def adapter_digest(path: Path) -> str:
    """Digest the adapter files a PEFT checkpoint must carry, or refuse a directory that carries none."""
    names = [
        name
        for name in ("adapter_config.json", "adapter_model.safetensors", "adapter_model.bin")
        if (path / name).is_file()
    ]
    if not names:
        raise InferenceError(
            f"adapter directory {str(path)!r} holds no adapter_config.json with adapter_model.safetensors or "
            f"adapter_model.bin; point --adapter at the checkpoint the SFT run saved"
        )
    digest = hashlib.sha256()
    for name in sorted(names):
        digest.update(name.encode("utf-8"))
        digest.update((path / name).read_bytes())
    return digest.hexdigest()


def response_template_sha256(tokenizer: Any) -> str:
    template = getattr(tokenizer, "response_template", None)
    if not isinstance(template, Mapping):
        raise InferenceError(
            "the tokenizer carries no response_template, so parse_response cannot read a tool call; load the "
            f"tokenizer at revision {MODEL_REVISION} with transformers 5.24.1"
        )
    canonical = json.dumps(dict(template), sort_keys=True, separators=(",", ":"))
    return sha256_text(canonical)


def _mapping(value: Any) -> dict[str, Any]:
    if isinstance(value, Mapping):
        return dict(value)
    if hasattr(value, "to_dict"):
        return dict(value.to_dict())
    raise InferenceError(f"expected a mapping, got {type(value).__name__}")


def _function_of(call: Mapping[str, Any]) -> Mapping[str, Any]:
    function = call.get("function")
    return function if isinstance(function, Mapping) else call


def normalize_tool_arguments(messages: Sequence[Any]) -> list[dict[str, Any]]:
    """The conversation with every wire-form call ``arguments`` parsed into a mapping.

    Inkling's template raises on a call whose arguments are JSON text, while the frozen dataset stores the OpenAI
    wire form. This is the canonicalization step the official template asks for, applied before every render.
    """
    if isinstance(messages, (str, bytes)) or not isinstance(messages, Sequence):
        raise InferenceError("messages must be a list of message mappings")
    normalized: list[dict[str, Any]] = []
    for message in messages:
        if not isinstance(message, Mapping):
            raise InferenceError(f"message {message!r} is not a mapping")
        message = dict(message)
        calls = message.get("tool_calls")
        if calls is None:
            normalized.append(message)
            continue
        if not isinstance(calls, list):
            raise InferenceError(f"message tool_calls {calls!r} is not a list")
        normalized_calls = []
        for call in calls:
            if not isinstance(call, Mapping):
                raise InferenceError(f"tool call {call!r} is not a mapping")
            call = dict(call)
            function = _function_of(call)
            if not isinstance(function, Mapping):
                raise InferenceError(f"tool call {call!r} has no function mapping")
            function = dict(function)
            arguments = function.get("arguments")
            if isinstance(arguments, str):
                name = function.get("name", "<unknown>")
                try:
                    arguments = json.loads(arguments) if arguments.strip() else {}
                except (ValueError, RecursionError) as error:
                    raise InferenceError(
                        f"tool call {name!r} carries arguments that are not valid JSON ({error}); store the "
                        f"arguments as a JSON object or its canonical text"
                    ) from error
                if not isinstance(arguments, dict):
                    raise InferenceError(
                        f"tool call {name!r} carries arguments that are not a JSON object; the template writes one "
                        f"block per argument and needs a mapping"
                    )
                function["arguments"] = arguments
            call["function"] = function
            normalized_calls.append(call)
        message["tool_calls"] = normalized_calls
        normalized.append(message)
    return normalized


def assistant_turn_from_parsed(parsed: Any, raw_text: str, hit_output_cap: bool) -> AssistantTurn:
    """Turn ``parse_response``'s mapping into one turn, keeping malformed call arguments visible as text."""
    if isinstance(parsed, list):
        if len(parsed) != 1:
            raise InferenceError(f"parse_response returned {len(parsed)} messages for one sequence")
        parsed = parsed[0]
    message = _mapping(parsed)
    content = message.get("content")
    reasoning = message.get("reasoning_content", message.get("reasoning"))
    calls = message.get("tool_calls") or []
    if not isinstance(calls, list):
        raise InferenceError(f"parse_response returned tool_calls {calls!r}, not a list")
    parsed_calls: list[ToolCall] = []
    for call in calls:
        if not isinstance(call, Mapping):
            raise InferenceError(f"parse_response returned tool call {call!r}, not a mapping")
        function = _function_of(call)
        name = function.get("name")
        if not isinstance(name, str) or not name:
            raise InferenceError(f"parse_response returned a tool call with no function name: {call!r}")
        arguments = function.get("arguments", {})
        if isinstance(arguments, str):
            try:
                decoded = json.loads(arguments) if arguments.strip() else {}
            except (ValueError, RecursionError):
                decoded = arguments
            arguments = decoded
        call_id = call.get("id")
        parsed_calls.append(ToolCall(name=name, arguments=arguments, id=call_id if isinstance(call_id, str) else ""))
    return AssistantTurn(
        content=content.strip() if isinstance(content, str) and content.strip() else None,
        reasoning=reasoning if isinstance(reasoning, str) and reasoning.strip() else None,
        tool_calls=tuple(parsed_calls),
        raw_text=raw_text,
        hit_output_cap=hit_output_cap,
    )


class OfficialBackend:
    """The official transformers text path on one CUDA device, with an optional PEFT adapter."""

    def __init__(
        self,
        adapter: str | Path | None = None,
        *,
        device: str = "cuda:0",
        local_files_only: bool = False,
    ) -> None:
        # Optional at import time: the CPU fixtures and the plan must run without torch.
        import torch  # noqa: PLC0415
        from transformers import AutoModelForMultimodalLM, AutoProcessor  # noqa: PLC0415

        self._torch = torch
        self._device = device
        self._processor = AutoProcessor.from_pretrained(
            MODEL_ID, revision=MODEL_REVISION, local_files_only=local_files_only
        )
        template = getattr(self._processor, "chat_template", None)
        if isinstance(template, Mapping):
            values = list(template.values())
            if len(values) != 1:
                raise InferenceError(
                    f"the processor at {MODEL_ID}@{MODEL_REVISION} exposes {len(values)} chat templates; the pin "
                    f"names one template and cannot choose between them"
                )
            template = values[0]
        if not isinstance(template, str):
            raise InferenceError(
                f"the processor at {MODEL_ID}@{MODEL_REVISION} exposes no single chat template; load the "
                f"checkpoint's own tokenizer/processor at the pinned revision"
            )
        self.template_sha256 = sha256_text(template)
        if self.template_sha256 != CHAT_TEMPLATE_SHA256:
            raise InferenceError(
                f"the chat template of {MODEL_ID}@{MODEL_REVISION} hashes to {self.template_sha256}, not the "
                f"pinned {CHAT_TEMPLATE_SHA256}; clear the Hub snapshot and load the pinned revision"
            )
        tokenizer = getattr(self._processor, "tokenizer", None)
        self.response_template_sha256 = response_template_sha256(tokenizer)
        if self.response_template_sha256 != RESPONSE_TEMPLATE_SHA256:
            raise InferenceError(
                f"the response template of {MODEL_ID}@{MODEL_REVISION} hashes to {self.response_template_sha256}, "
                f"not the pinned {RESPONSE_TEMPLATE_SHA256}; the parser would score a different wire format"
            )
        self._model = AutoModelForMultimodalLM.from_pretrained(
            MODEL_ID,
            revision=MODEL_REVISION,
            dtype=torch.bfloat16,
            device_map={"": device},
            local_files_only=local_files_only,
        )
        commit = getattr(self._model.config, "_commit_hash", None)
        if commit is not None and commit != MODEL_REVISION:
            raise InferenceError(
                f"the model resolved to commit {commit}, not the pinned {MODEL_REVISION}; pin the cache and retry"
            )
        self._adapter = str(adapter) if adapter is not None else None
        self._adapter_sha256 = None
        if self._adapter is not None:
            adapter_path = Path(self._adapter)
            self._adapter_sha256 = adapter_digest(adapter_path)
            self._model.load_adapter(self._adapter, adapter_name="sft")
            self._model.set_adapter("sft")
        self._model.eval()
        self.side = "adapter" if self._adapter is not None else "base"

    def complete(self, messages: Sequence[dict[str, Any]], tools: Sequence[dict[str, Any]]) -> AssistantTurn:
        messages = normalize_tool_arguments(messages)
        try:
            inputs = self._processor.apply_chat_template(
                messages,
                tools=list(tools),
                tokenize=True,
                add_generation_prompt=True,
                return_dict=True,
                return_tensors="pt",
                reasoning_effort=REASONING_EFFORT,
            )
        except Exception as error:  # a template refusal is a row error, not a run-wide abort
            raise InferenceError(f"the pinned template could not render this conversation: {error}") from error
        if hasattr(inputs, "to"):
            inputs = inputs.to(self._device)
        else:
            inputs = {name: value.to(self._device) for name, value in inputs.items()}
        prompt_ids = inputs["input_ids"]
        prompt_length = int(prompt_ids.shape[-1])
        with self._torch.inference_mode():
            generated = self._model.generate(
                **inputs,
                max_new_tokens=MAX_NEW_TOKENS,
                do_sample=False,
            )
        output_ids = generated[0][prompt_length:]
        hit_output_cap = int(output_ids.shape[-1]) >= MAX_NEW_TOKENS
        try:
            raw_text = self._processor.decode(output_ids, skip_special_tokens=False)
            parsed = self._processor.parse_response(output_ids, prefix=prompt_ids[0], tools=list(tools))
        except Exception as error:  # a generation the parser cannot read is one row's failure
            raise InferenceError(f"the official parser could not read the generated turn: {error}") from error
        return assistant_turn_from_parsed(parsed, raw_text, hit_output_cap)

    def provenance(self) -> dict[str, Any]:
        return {
            "model": MODEL_ID,
            "revision": MODEL_REVISION,
            "template_sha256": self.template_sha256,
            "response_template_sha256": self.response_template_sha256,
            "adapter": self._adapter,
            "adapter_sha256": self._adapter_sha256,
            "side": self.side,
            "reasoning_effort": REASONING_EFFORT,
            "max_new_tokens": MAX_NEW_TOKENS,
            "max_tool_result_chars": MAX_TOOL_RESULT_CHARS,
            "device": self._device,
            "dtype": "bfloat16",
            "torch": _package_version("torch"),
            "transformers": _package_version("transformers"),
            "peft": _package_version("peft"),
        }

    def close(self) -> None:
        self._model = None
        self._processor = None
        gc.collect()
        if self._torch.cuda.is_available():
            self._torch.cuda.empty_cache()


def _package_version(name: str) -> str | None:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return None
