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

from halo.data.pipeline.text_rows import resolve_native_batch_encode
from halo.model_loading.tokenizer_backend import GigatokenTokenizerProxy, resolve_arrow_raw_encoder

logger = logging.getLogger(__name__)

# Keep the native encoding and EOS scratch buffers bounded on large sources.
_BATCH_ROWS = 1_024
# Use the parallel tokenizer when affected batches cover more than one eighth of the rows.
_SERIAL_FALLBACK_SHARE_DENOMINATOR = 8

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


def _unicode_batch_starts(texts: pa.ChunkedArray) -> set[int] | None:
    """Return absolute starts of affected batches, or request the parallel path."""
    matches = pc.match_substring_regex(texts, _NEW_UNICODE)
    affected = set()
    if not pc.any(matches).as_py():
        return affected

    offset = fallback_rows = 0
    for chunk in texts.chunks:
        for start in range(0, len(chunk), _BATCH_ROWS):
            absolute = offset + start
            rows = min(_BATCH_ROWS, len(chunk) - start)
            if pc.any(matches.slice(absolute, rows)).as_py():
                fallback_rows += rows
                if fallback_rows * _SERIAL_FALLBACK_SHARE_DENOMINATOR > len(texts):
                    return None
                affected.add(absolute)
        offset += len(chunk)
    return affected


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
    native_encode = resolve_native_batch_encode(wrapped)
    if native_encode is None or not isinstance(wrapped.eos_token_id, int):
        return None
    affected = _unicode_batch_starts(texts)
    if affected is None:
        logger.info("Unicode fallback spans many batches; using the configured parallel tokenizer.")
        return None
    try:
        import awkward as ak  # noqa: PLC0415 - part of the optional gigatoken extra.

        encoder = resolve_arrow_raw_encoder(tokenizer)
    except (ImportError, TypeError, ValueError, RuntimeError) as exc:
        logger.warning("Arrow text bake unavailable (%s); using the configured text tokenizer.", type(exc).__name__)
        return None
    if encoder is None:
        return None

    def batches():
        offset = 0
        for chunk in texts.chunks:
            for start in range(0, len(chunk), _BATCH_ROWS):
                text_batch = chunk.slice(start, _BATCH_ROWS)
                if offset + start in affected:
                    encoded = native_encode(text_batch.to_pylist(), add_special_tokens=False)
                    token_ids = pa.array(
                        [item.ids + [wrapped.eos_token_id] for item in encoded],
                        type=pa.list_(pa.int32()),
                    )
                else:
                    layout = ak.from_arrow(text_batch, highlevel=False)
                    # Gigatoken accepts an Awkward string layout with 64-bit offsets.
                    offsets = ak.index.Index64(layout.offsets.data)
                    strings = ak.Array(
                        ak.contents.ListOffsetArray(offsets, layout.content, parameters=layout.parameters)
                    )
                    ids = encoder.encode_batch(strings)
                    endings = np.full((len(text_batch), 1), wrapped.eos_token_id, dtype=np.uint32)
                    with_eos = ak.concatenate((ids, endings), axis=1)
                    token_ids = ak.to_arrow(with_eos, extensionarray=False).cast(pa.list_(pa.int32()))
                mask = pa.array(np.ones(len(token_ids.values), dtype=np.int8))
                attention_mask = pa.ListArray.from_arrays(token_ids.offsets, mask)
                yield pa.record_batch([token_ids, attention_mask], names=["input_ids", "attention_mask"])
            offset += len(chunk)

    fingerprint = Hasher.hash(
        (
            "arrow_text_eos_v3_unicode_parallel_fallback",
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
