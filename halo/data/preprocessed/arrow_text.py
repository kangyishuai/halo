"""Arrow-to-Arrow tokenization for an optional single-process packed text bake."""

import logging
from importlib.metadata import version
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
from datasets import Dataset
from datasets.fingerprint import Hasher
from datasets.table import MemoryMappedTable

from halo.model_loading.tokenizer_backend import (
    GigatokenTokenizerProxy,
    resolve_arrow_raw_encoder,
    resolve_native_batch_encode,
)

logger = logging.getLogger(__name__)

# Keep the native encoding and EOS scratch buffers bounded on large sources.
_BATCH_ROWS = 4_096


def bake_arrow_text(dataset: Dataset, tokenizer, text_field: str, spool_path: Path | None = None) -> Dataset | None:
    """Encode unindexed, nonempty plain text with EOS and the usual all-ones mask."""
    if dataset._indices is not None or dataset.format["type"] is not None or text_field not in dataset.column_names:
        return None
    texts = dataset.data.column(text_field)
    if (
        not len(texts)
        or texts.null_count
        or not (pa.types.is_string(texts.type) or pa.types.is_large_string(texts.type))
        or pc.any(pc.equal(texts, "")).as_py()
    ):
        return None

    wrapped = tokenizer.wrapped_tokenizer if type(tokenizer) is GigatokenTokenizerProxy else tokenizer
    if resolve_native_batch_encode(wrapped) is None or not isinstance(wrapped.eos_token_id, int):
        return None
    try:
        import awkward as ak  # noqa: PLC0415 - part of the optional gigatoken extra.

        encoder = resolve_arrow_raw_encoder(tokenizer)
    except (ImportError, TypeError, ValueError, RuntimeError) as exc:
        logger.warning("Arrow text bake unavailable (%s); using the configured text tokenizer.", type(exc).__name__)
        return None
    if encoder is None:
        return None

    ones = _Ones()

    def batches():
        for chunk in texts.chunks:
            for start in range(0, len(chunk), _BATCH_ROWS):
                text_batch = chunk.slice(start, _BATCH_ROWS)
                layout = ak.from_arrow(text_batch, highlevel=False)
                # Gigatoken accepts an Awkward string layout with 64-bit offsets.
                offsets = ak.index.Index64(layout.offsets.data)
                strings = ak.Array(ak.contents.ListOffsetArray(offsets, layout.content, parameters=layout.parameters))
                ids = encoder.encode_batch(strings)
                token_ids = _ids_with_eos(ak, ids, wrapped.eos_token_id)
                attention_mask = ones.mask(token_ids)
                yield pa.record_batch([token_ids, attention_mask], names=["input_ids", "attention_mask"])

    fingerprint = Hasher.hash(
        (
            "arrow_text_eos_v1",
            dataset._fingerprint,
            text_field,
            wrapped.backend_tokenizer.to_str(),
            wrapped.eos_token_id,
            version("gigatoken"),
        )
    )
    if spool_path is None:
        table = pa.Table.from_batches(batches())
    else:
        rows = batches()
        first = next(rows)
        with spool_path.open("xb") as output, pa.ipc.new_stream(output, first.schema) as writer:
            writer.write_batch(first)
            for batch in rows:
                writer.write_batch(batch)
        table = MemoryMappedTable.from_file(str(spool_path))
    return Dataset(table, split=dataset.split, fingerprint=fingerprint)


def _ids_with_eos(ak, ids, eos_token_id):
    """Append one EOS per row, directly producing the signed Arrow representation."""
    layout = ids.layout
    if (
        isinstance(layout, ak.contents.ListOffsetArray)
        and isinstance(layout.content, ak.contents.NumpyArray)
        and 0 <= eos_token_id <= 2**31 - 1
    ):
        packed = _pack_dense_ids(layout.offsets.data, layout.content.data, eos_token_id)
        if packed is not None:
            return packed
    endings = np.full((len(ids), 1), eos_token_id, dtype=np.uint32)
    with_eos = ak.concatenate((ids, endings), axis=1)
    return ak.to_arrow(with_eos, extensionarray=False).cast(pa.list_(pa.int32()))


def _pack_dense_ids(offsets, values, eos_token_id):
    """Use a single data allocation for a dense, possibly sliced batch with checked indices."""
    if (
        not isinstance(offsets, np.ndarray)
        or not isinstance(values, np.ndarray)
        or offsets.ndim != 1
        or offsets.dtype.kind not in "iu"
        or not len(offsets)
        or values.ndim != 1
        or values.dtype != np.uint32
    ):
        return None
    start, end = int(offsets[0]), int(offsets[-1])
    n = len(offsets) - 1
    size = end - start + n
    if start < 0 or end > len(values) or size > 2**31 - 1 or np.any(offsets[1:] < offsets[:-1]):
        return None
    if end > start and values[start:end].max() > 2**31 - 1:
        return None
    dest = np.empty(size, dtype=np.int32)
    positions = offsets.tolist()
    # Bounds are checked above. One new offset per row, including empty rows.
    dst_offsets = np.arange(n + 1, dtype=np.int32)
    dst_offsets += (offsets - start).astype(np.int32, copy=False)
    for i, left in enumerate(positions[:-1]):
        right = positions[i + 1]
        stop = right - start + i
        dest[left - start + i : stop] = values[left:right]
        dest[stop] = eos_token_id
    return pa.ListArray.from_arrays(pa.array(dst_offsets), pa.array(dest))


class _Ones:
    """The immutable mask storage can be shared by batches within a single bake."""

    def __init__(self):
        self._data = b""

    def mask(self, lists):
        count = len(lists.values)
        if len(self._data) < count:
            self._data = b"\x01" * count
        mask = pa.Array.from_buffers(pa.int8(), count, [None, pa.py_buffer(self._data).slice(0, count)])
        return pa.ListArray.from_arrays(lists.offsets, mask)
