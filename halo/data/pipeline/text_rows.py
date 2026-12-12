"""Text row processors: the per-row chat render and tokenization a coordinated map runs over a text corpus."""

import functools
from collections.abc import Callable
from typing import Any

import numpy as np
from transformers import PreTrainedTokenizer
from transformers.tokenization_utils_tokenizers import TokenizersBackend

from halo.data.chat_render import (
    render_chat_template,
    render_conversation,
    tokenize_rendered,
    tokenize_training_conversation,
    warn_if_reply_misses_generation_prompt,
)
from halo.data.conversation import (
    TEMPLATE_COLUMN_KNOBS,
    chat_template_kwargs,
    reject_image_content,
    resolve_json_value,
)
from halo.data.pipeline.rejected_rows import build_rejection_row, is_valid_example
from halo.data.token_alignment import ALIGNED_ROW_COLUMNS, tokenize_aligned_training_conversation
from halo.models.introspection.context_window import is_bounded_length

_TEXT_RENDER_KNOBS = (
    "conversation_field",
    "system_prompt",
    "model_supports_system_role",
    "interleaved_thinking",
    *TEMPLATE_COLUMN_KNOBS,
)

TEXT_TOKENIZE_BATCH_ROWS = 128


def text_render_kwargs(args) -> dict[str, Any]:
    """One dict for a text renderer and its map-cache key, so the key cannot miss a knob the render reads."""
    return {name: getattr(args, name) for name in _TEXT_RENDER_KNOBS}


def render_row_conversation(
    row: dict[str, Any],
    tokenizer: PreTrainedTokenizer,
    conversation_field: str,
    system_prompt: str | None = None,
    model_supports_system_role: bool = True,
    add_generation_prompt: bool = False,
    interleaved_thinking: bool = False,
    tools_field: str | None = None,
    reasoning_effort_field: str | None = None,
) -> str:
    """``add_generation_prompt`` drops the final message: on the generation-eval path the trailing assistant turn is
    the reference answer to regenerate."""
    conversation = resolve_json_value(row[conversation_field])
    if add_generation_prompt:
        conversation = conversation[:-1]

    return render_conversation(
        tokenizer,
        conversation,
        row,
        conversation_field=conversation_field,
        system_prompt=system_prompt,
        model_supports_system_role=model_supports_system_role,
        add_generation_prompt=add_generation_prompt,
        interleaved_thinking=interleaved_thinking,
        tools_field=tools_field,
        reasoning_effort_field=reasoning_effort_field,
    )


def tokenize_training_row(
    row: dict[str, Any],
    tokenizer: PreTrainedTokenizer,
    eos_token_ids: frozenset[int],
    *,
    conversation_field: str,
    **render_kwargs,
):
    """One row's whole conversation as an untruncated training row (:func:`tokenize_training_conversation`)."""
    encoded, _ = tokenize_training_conversation(
        tokenizer,
        resolve_json_value(row[conversation_field]),
        row,
        eos_token_ids,
        conversation_field=conversation_field,
        **render_kwargs,
    )
    return encoded


def tokenize_aligned_training_row(
    row: dict[str, Any],
    tokenizer: PreTrainedTokenizer,
    teacher_tokenizer: PreTrainedTokenizer,
    eos_token_ids: frozenset[int],
    *,
    conversation_field: str,
    **render_kwargs,
) -> dict[str, list[int] | np.ndarray]:
    """:func:`tokenize_training_row` plus the teacher's tokens of the same text and the groups aligning the two
    (:func:`~halo.data.token_alignment.tokenize_aligned_training_conversation`), as int32 arrays: ``datasets`` stores
    ``input_ids`` as int32 by its name alone and would store these as int64."""
    tokenized = tokenize_aligned_training_conversation(
        tokenizer,
        teacher_tokenizer,
        resolve_json_value(row[conversation_field]),
        row,
        eos_token_ids,
        conversation_field=conversation_field,
        **render_kwargs,
    )
    return tokenized | {name: np.asarray(tokenized[name], dtype=np.int32) for name in ALIGNED_ROW_COLUMNS}


def prepare_generative_row(row, tokenizer, max_length, tools_field=None, reasoning_effort_field=None):
    """``row["prompt"]`` messages to a tokenized, padded generation prompt, capped at a bounded ``max_length``."""
    reject_image_content(row["prompt"], "prompt field 'prompt'")
    constructed_prompt = render_chat_template(
        tokenizer,
        row["prompt"],
        add_generation_prompt=True,
        **chat_template_kwargs(
            row, interleaved_thinking=False, tools_field=tools_field, reasoning_effort_field=reasoning_effort_field
        ),
    )
    # An unset cap means no cap: HF resolves `truncation=True, max_length=None` to the model_max_length.
    return tokenize_rendered(
        tokenizer,
        constructed_prompt,
        for_generation=True,
        truncation=is_bounded_length(max_length),
        padding=True,
        max_length=max_length,
    )


def build_chat_row_processor(
    tokenizer: PreTrainedTokenizer,
    max_length: int,
    conversation_field: str,
    system_prompt: str | None = None,
    model_supports_system_role: bool = True,
    add_generation_prompt: bool = False,
    interleaved_thinking: bool = False,
    tools_field: str | None = None,
    reasoning_effort_field: str | None = None,
    *,
    eos_token_ids: frozenset[int],
    teacher_tokenizer: PreTrainedTokenizer | None = None,
) -> Callable[[dict[str, Any]], dict[str, Any]]:
    """A row map that chat-templates and tokenizes; a row over ``max_length`` becomes the typed rejection row.
    ``eos_token_ids`` are the model's terminators, which decide whether a training row's last turn is closed. A
    ``teacher_tokenizer`` adds the teacher's tokens of each training row and their alignment
    (:func:`tokenize_aligned_training_row`), the row dropped when either side is over ``max_length``."""
    if not add_generation_prompt:
        warn_if_reply_misses_generation_prompt(tokenizer)
    none_example = build_rejection_row(tokenizer, truncation=True, padding=False, max_length=max_length)
    if teacher_tokenizer is not None:
        none_example.update({name: np.zeros(1, dtype=np.int32) for name in ALIGNED_ROW_COLUMNS})
    knobs = {
        "conversation_field": conversation_field,
        "system_prompt": system_prompt,
        "model_supports_system_role": model_supports_system_role,
        "interleaved_thinking": interleaved_thinking,
        "tools_field": tools_field,
        "reasoning_effort_field": reasoning_effort_field,
    }
    # Partials: the map's cache key reads a partial's bound arguments and skips a dict a closure captures.
    render_prompt = functools.partial(
        render_row_conversation, tokenizer=tokenizer, add_generation_prompt=True, **knobs
    )
    if teacher_tokenizer is None:
        tokenize_row = functools.partial(
            tokenize_training_row, tokenizer=tokenizer, eos_token_ids=eos_token_ids, **knobs
        )
    else:
        tokenize_row = functools.partial(
            tokenize_aligned_training_row,
            tokenizer=tokenizer,
            teacher_tokenizer=teacher_tokenizer,
            eos_token_ids=eos_token_ids,
            **knobs,
        )

    def process_row(row: dict[str, Any]) -> dict[str, Any]:
        if add_generation_prompt:
            # Generation prompts must not end with a tokenizer-appended turn terminator (Zaya-style).
            tokenized = tokenize_rendered(
                tokenizer, render_prompt(row), for_generation=True, truncation=False, padding=False
            )
        else:
            tokenized = tokenize_row(row)
        if max(len(tokenized["input_ids"]), len(tokenized.get("teacher_input_ids", ()))) > max_length:
            return none_example.copy()
        return tokenized

    return process_row


def _complete_text_row(
    ids: list[int],
    *,
    eos_id: int | None,
    max_length: int,
    append_eos: bool,
    truncate: bool,
) -> dict[str, Any]:
    """One raw document's row: the EOS is reserved before truncation, so a document at or over ``max_length`` keeps
    it."""
    add_eos = append_eos and eos_id is not None
    if truncate:
        cap = max_length - 1 if add_eos else max_length
        if len(ids) > cap:
            ids = ids[:cap]
    if add_eos:
        ids = ids + [eos_id]
    return {"input_ids": ids, "attention_mask": [1] * len(ids)}


def build_text_row_processor(
    tokenizer: PreTrainedTokenizer,
    max_length: int,
    text_field: str = "text",
    append_eos: bool = True,
    truncate: bool = True,
) -> Callable[[dict[str, Any]], dict[str, Any]]:
    """Row map for raw-text (pretraining) documents: a trailing EOS per document so packing keeps boundaries, the typed
    rejection row for empty text. ``truncate=False`` when packing leaves the overflow to the strategy (``bfd_split``
    keeps it, ``bfd`` drops it)."""
    eos_id = tokenizer.eos_token_id

    def process_row(row: dict[str, Any]) -> dict[str, Any]:
        text = row.get(text_field)
        if not isinstance(text, str) or not text:
            return build_rejection_row()
        ids = tokenizer(text, add_special_tokens=False, truncation=False)["input_ids"]
        return _complete_text_row(ids, eos_id=eos_id, max_length=max_length, append_eos=append_eos, truncate=truncate)

    return process_row


def _resolve_native_batch_encode(tokenizer: PreTrainedTokenizer):
    """The backend's batch encoder when the tokenizer keeps the plain ``TokenizersBackend`` encode semantics, else
    ``None``. A subclass overriding ``__call__``, ``_encode_plus`` or ``_batch_encode_plus`` may apply its own
    semantics (CodeLlama's fill-in-the-middle split), which the native path would bypass."""
    if not isinstance(tokenizer, TokenizersBackend):
        return None
    cls = type(tokenizer)
    if any(
        getattr(cls, name, None) is not getattr(TokenizersBackend, name, None)
        for name in ("__call__", "_encode_plus", "_batch_encode_plus")
    ):
        return None
    backend = tokenizer.backend_tokenizer
    fast = getattr(backend, "encode_batch_fast", None)
    # Preserve the wrapper for any active backend padding or truncation rules.
    if (
        fast is None
        or backend.truncation is not None
        or backend.padding is not None
        or backend.encode_special_tokens != tokenizer.split_special_tokens
    ):
        return None
    return fast


def _raw_text_batch_ids(tokenizer: PreTrainedTokenizer, documents: list[str]) -> list[list[int]]:
    # Fast tokenizers can return just the IDs without computing offsets or assembling unused batch fields.
    native = _resolve_native_batch_encode(tokenizer)
    if native is not None:
        return [encoding.ids for encoding in native(documents, add_special_tokens=False)]
    # The tokenizer's own single-document path: an overridden encode keeps its semantics, and an object with no proven
    # list support is never handed one.
    return [tokenizer(document, add_special_tokens=False, truncation=False)["input_ids"] for document in documents]


def build_text_batch_row_processor(
    tokenizer: PreTrainedTokenizer,
    max_length: int,
    text_field: str = "text",
    append_eos: bool = True,
    truncate: bool = True,
    drop_rejected: bool = False,
) -> Callable[[dict[str, Any]], dict[str, Any]]:
    """Batched form of :func:`build_text_row_processor`: encode natively where compatible and finish each document alone, so
    an empty, invalid or over-length document keeps the single-row map's rejection, EOS and truncation rules.
    ``drop_rejected`` omits the rows :func:`~halo.data.pipeline.rejected_rows.is_valid_example` refuses from the batch
    itself, so no later filter pass has to read the token lists back; the default emits the typed rejection row."""
    eos_id = tokenizer.eos_token_id

    def process_batch(rows: dict[str, Any]) -> dict[str, Any]:
        # A wrong text_field rejects every row, as the single-row map's ``row.get`` does, so the dropped split still
        # raises the config message naming text_field rather than a KeyError.
        texts = rows[text_field] if text_field in rows else [None] * len(next(iter(rows.values())))
        documents = [text for text in texts if isinstance(text, str) and text]
        # The mask returned here is discarded: every kept row's mask is rebuilt as all ones below.
        encoded = _raw_text_batch_ids(tokenizer, documents) if documents else []
        ids = iter(encoded)
        finished = []
        for text in texts:
            if not isinstance(text, str) or not text:
                if not drop_rejected:
                    finished.append(build_rejection_row())
                continue
            row = _complete_text_row(
                next(ids), eos_id=eos_id, max_length=max_length, append_eos=append_eos, truncate=truncate
            )
            if not drop_rejected or is_valid_example(row):
                finished.append(row)
        return {column: [row[column] for row in finished] for column in ("input_ids", "attention_mask")}

    return process_batch
