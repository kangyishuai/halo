"""Arrow-to-Arrow tokenization for an optional single-process packed text bake."""

import logging
import os
from concurrent.futures import ThreadPoolExecutor
from importlib.metadata import version
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
from datasets import Dataset
from datasets.fingerprint import Hasher
from datasets.table import MemoryMappedTable

from halo.data.preprocessed.overlap_text import take_encoder
from halo.env import env_flag
from halo.model_loading.tokenizer_backend import (
    GigatokenTokenizerProxy,
    resolve_arrow_raw_encoder,
    resolve_native_batch_encode,
)

logger = logging.getLogger(__name__)

# Keep the native encoding and EOS scratch buffers bounded on large sources.
_BATCH_ROWS = 1_024

# Unicode 16.0/17.0 assignments from the pinned Unicode DerivedAge 17.0.0 table.
_NEW_UNICODE = (
    "[\\x{0897}\\x{1B4E}-\\x{1B4F}\\x{1B7F}\\x{1C89}-\\x{1C8A}\\x{2427}-\\x{2429}\\x{3"
    "1E4}-\\x{31E5}\\x{A7CB}-\\x{A7CD}\\x{A7DA}-\\x{A7DC}\\x{105C0}-\\x{105F3}\\x{10D"
    "40}-\\x{10D65}\\x{10D69}-\\x{10D85}\\x{10D8E}-\\x{10D8F}\\x{10EC2}-\\x{10EC4}\\x"
    "{10EFC}\\x{11380}-\\x{11389}\\x{1138B}\\x{1138E}\\x{11390}-\\x{113B5}\\x{113B7}"
    "-\\x{113C0}\\x{113C2}\\x{113C5}\\x{113C7}-\\x{113CA}\\x{113CC}-\\x{113D5}\\x{113"
    "D7}-\\x{113D8}\\x{113E1}-\\x{113E2}\\x{116D0}-\\x{116E3}\\x{11BC0}-\\x{11BE1}\\x"
    "{11BF0}-\\x{11BF9}\\x{11F5A}\\x{13460}-\\x{143FA}\\x{16100}-\\x{16139}\\x{16D40"
    "}-\\x{16D79}\\x{18CFF}\\x{1CC00}-\\x{1CCF9}\\x{1CD00}-\\x{1CEB3}\\x{1E5D0}-\\x{1"
    "E5FA}\\x{1E5FF}\\x{1F8B2}-\\x{1F8BB}\\x{1F8C0}-\\x{1F8C1}\\x{1FA89}\\x{1FA8F}\\x"
    "{1FABE}\\x{1FAC6}\\x{1FADC}\\x{1FADF}\\x{1FAE9}\\x{1FBCB}-\\x{1FBEF}\\x{088F}\\x"
    "{0C5C}\\x{0CDC}\\x{1ACF}-\\x{1ADD}\\x{1AE0}-\\x{1AEB}\\x{20C1}\\x{2B96}\\x{A7CE}"
    "-\\x{A7CF}\\x{A7D2}\\x{A7D4}\\x{A7F1}\\x{FBC3}-\\x{FBD2}\\x{FD90}-\\x{FD91}\\x{FD"
    "C8}-\\x{FDCE}\\x{10940}-\\x{10959}\\x{10EC5}-\\x{10EC7}\\x{10ED0}-\\x{10ED8}\\x{"
    "10EFA}-\\x{10EFB}\\x{11B60}-\\x{11B67}\\x{11DB0}-\\x{11DDB}\\x{11DE0}-\\x{11DE9"
    "}\\x{16EA0}-\\x{16EB8}\\x{16EBB}-\\x{16ED3}\\x{16FF2}-\\x{16FF6}\\x{187F8}-\\x{1"
    "87FF}\\x{18D09}-\\x{18D1E}\\x{18D80}-\\x{18DF2}\\x{1CCFA}-\\x{1CCFC}\\x{1CEBA}-"
    "\\x{1CED0}\\x{1CEE0}-\\x{1CEF0}\\x{1E6C0}-\\x{1E6DE}\\x{1E6E0}-\\x{1E6F5}\\x{1E6"
    "FE}-\\x{1E6FF}\\x{1F6D8}\\x{1F777}-\\x{1F77A}\\x{1F8D0}-\\x{1F8D8}\\x{1FA54}-\\x"
    "{1FA57}\\x{1FA8A}\\x{1FA8E}\\x{1FAC8}\\x{1FACD}\\x{1FAEA}\\x{1FAEF}\\x{1FBFA}\\x"
    "{2B73A}-\\x{2B73F}\\x{2CEA2}-\\x{2CEAD}\\x{323B0}-\\x{33479}]"
)


def _contains_recent_codepoint(values: pa.ChunkedArray) -> bool:
    return bool(pc.any(pc.match_substring_regex(values, _NEW_UNICODE)).as_py())


def _needs_configured_tokenizer(texts: pa.ChunkedArray) -> bool:
    """Preserve the whole-split compatibility gate, scanning independent row ranges in parallel."""
    available = (
        min(pa.cpu_count(), len(os.sched_getaffinity(0))) if hasattr(os, "sched_getaffinity") else pa.cpu_count()
    )
    workers = min(available, (len(texts) + _BATCH_ROWS - 1) // _BATCH_ROWS)
    if workers < 2:
        return _contains_recent_codepoint(texts)
    span = max(_BATCH_ROWS, (len(texts) + 2 * workers - 1) // (2 * workers))
    slices = (texts.slice(start, span) for start in range(0, len(texts), span))
    with ThreadPoolExecutor(max_workers=workers) as pool:
        flags = list(pool.map(_contains_recent_codepoint, slices))
    return any(flags)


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
        or _needs_configured_tokenizer(texts)
    ):
        return None

    wrapped = tokenizer.wrapped_tokenizer if type(tokenizer) is GigatokenTokenizerProxy else tokenizer
    if resolve_native_batch_encode(wrapped) is None or not isinstance(wrapped.eos_token_id, int):
        return None
    try:
        import awkward as ak  # noqa: PLC0415 - part of the optional gigatoken extra.

        prepared = take_encoder(tokenizer) if env_flag("HALO_OVERLAP_TEXT") else None
        encoder = (
            resolve_arrow_raw_encoder(tokenizer, prepared)
            if prepared is not None
            else resolve_arrow_raw_encoder(tokenizer)
        )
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
