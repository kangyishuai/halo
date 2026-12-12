"""The rows a row map emits for a dropped row, the predicate dropping them, and the report of what a filter dropped."""

import logging
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
from datasets import Dataset, DatasetDict

from halo.runtime.ranks import is_local_main_process, launcher_global_world_size

logger = logging.getLogger(__name__)

# The dropped share of a corpus past which the drop is a likely config bug, reported as a WARNING.
_HIGH_REJECTION_WARN_FRACTION = 0.5


def build_rejection_row(tokenizer=None, **tokenizer_kwargs) -> dict[str, list]:
    """The typed row a tokenizing map emits for a dropped row, each column a one-element list of the real type. Never
    ``None`` or ``[]``: a worker whose first batch is all rejected would infer a ``null`` column and fail casting the
    real batches. :func:`is_valid_example` drops it on the ``[0]`` attention mask."""
    if tokenizer is None:
        return {"input_ids": [0], "attention_mask": [0]}
    sample = tokenizer("sample", **tokenizer_kwargs)
    return {key: [0] if key == "attention_mask" else (list(values[:1]) or [0]) for key, values in sample.items()}


def _blank_text(content: Any) -> Any:
    """``content`` with its text emptied, in its own shape; a non-text part stays content-bearing, so is refused."""
    if not isinstance(content, list):
        return ""
    if any(part.get("type") != "text" for part in content):
        raise ValueError(f"Only text content can be blanked, got parts of type {[p.get('type') for p in content]}.")
    return [{**part, "text": ""} for part in content]


def blank_conversation(messages: list[dict[str, Any]] | None = None) -> list[dict[str, Any]]:
    """``messages`` with all text blanked, or one blank user turn. Keys and shapes stay, matching the Arrow struct."""
    if not messages:
        return [{"role": "user", "content": ""}]
    return [{**message, "content": _blank_text(message.get("content"))} for message in messages]


def is_content_bearing(value: Any) -> bool:
    """Not ``None``, a blank string or an empty list; a message or text-part list only when some text is non-blank."""
    if value is None:
        return False
    if isinstance(value, str):
        return bool(value.strip())
    if isinstance(value, list):
        if not value:
            return False
        if all(isinstance(item, dict) and ("role" in item or "content" in item) for item in value):
            return any(is_content_bearing(item.get("content")) for item in value)
        if all(isinstance(item, dict) and item.get("type") == "text" for item in value):
            return any(is_content_bearing(item.get("text")) for item in value)
    return True


def is_valid_example(row: dict[str, Any], filter_field: str = "input_ids") -> bool:
    """A content-bearing ``filter_field`` and an ``attention_mask``, where present, that is not all zero."""
    if not is_content_bearing(row.get(filter_field)):
        return False
    mask = row.get("attention_mask")
    return mask is None or any(mask)


def _is_sequence(column_type: pa.DataType) -> bool:
    return pa.types.is_list(column_type) or pa.types.is_large_list(column_type)


def _every_mask_has_a_nonzero(column: pa.ChunkedArray) -> bool:
    """``any(mask)`` per row, from the list offsets and one vectorized reduction per chunk; false on an empty cell."""
    for chunk in column.chunks:
        values = chunk.values
        if values.null_count:
            return False
        offsets = chunk.offsets.to_numpy()
        if len(offsets) < 2:
            continue
        # An empty list makes ``any`` false and leaves reduceat with no segment; both mean the proof cannot hold.
        if np.any(np.diff(offsets) <= 0):
            return False
        begin, end = int(offsets[0]), int(offsets[-1])
        values = chunk.values.slice(begin, end - begin)
        nonzero = (
            values.to_numpy(zero_copy_only=False)
            if pa.types.is_boolean(values.type)
            else pc.not_equal(values, 0).to_numpy(zero_copy_only=False)
        )
        if not np.logical_or.reduceat(nonzero, offsets[:-1] - begin).all():
            return False
    return True


def all_rows_valid(dataset: Dataset, filter_field: str = "input_ids") -> bool:
    """Whether every row passes :func:`is_valid_example`, proved from the Arrow table instead of a Python row loop.

    ``False`` covers a failing row and a table outside the proven shape (a view, a null cell, a non-list column, an
    empty split), so a caller that skips work on ``True`` must run the real filter on ``False``. The proof reads list
    lengths, offsets and mask values only; it never materializes a row.
    """
    if not isinstance(dataset, Dataset) or dataset._indices is not None or len(dataset) == 0:
        return False
    # A transform or column projection can change what the row predicate actually receives.
    row_format = dataset.format
    if row_format["type"] is not None or row_format["columns"] != dataset.column_names or row_format["format_kwargs"]:
        return False
    table = dataset.data.table
    if filter_field not in table.column_names:
        return False
    inputs = table.column(filter_field)
    if inputs.null_count or not _is_sequence(inputs.type) or not pa.types.is_integer(inputs.type.value_type):
        return False
    if pc.min(pc.list_value_length(inputs)).as_py() < 1:
        return False
    if "attention_mask" not in table.column_names:
        return True
    mask = table.column("attention_mask")
    if mask.null_count or not _is_sequence(mask.type):
        return False
    if not (pa.types.is_integer(mask.type.value_type) or pa.types.is_boolean(mask.type.value_type)):
        return False
    return _every_mask_has_a_nonzero(mask)


def should_skip_rejection_filter(dataset: Dataset, filter_field: str = "input_ids") -> bool:
    """Whether a single-process run may skip the per-row filter: one launched process and every row proven valid. A
    multi-process launch keeps the coordinated filter, whose cache file and store joins are collective."""
    return launcher_global_world_size() == 1 and all_rows_valid(dataset, filter_field)


def dataset_total_size(dataset: Dataset | DatasetDict) -> int:
    if isinstance(dataset, Dataset):
        return len(dataset)
    return sum(len(ds) for ds in dataset.values())


def report_rejected_rows(original_size: int, kept_size: int, context: str) -> None:
    """A WARNING past :data:`_HIGH_REJECTION_WARN_FRACTION`, as a vanishing corpus is a config bug; INFO below."""
    if not is_local_main_process():
        return
    rejected = original_size - kept_size
    fraction = rejected / original_size if original_size > 0 else 0.0
    message = f"Filtered out {rejected}/{original_size} examples ({100 * fraction:.1f}%) rejected during {context}"
    if fraction >= _HIGH_REJECTION_WARN_FRACTION:
        logger.warning(
            f"{message}. A rejection rate this high usually means a config bug — an "
            f"assistant_message_template that never matches the rendered turns, a wrong "
            f"conversation/text field, or a max_length below the typical sequence length."
        )
    else:
        logger.info(message)
