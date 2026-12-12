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
_BATCH_ROWS = 1_024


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

    def batches():
        for chunk in texts.chunks:
            for start in range(0, len(chunk), _BATCH_ROWS):
                text_batch = chunk.slice(start, _BATCH_ROWS)
                layout = ak.from_arrow(text_batch, highlevel=False)
                # Gigatoken accepts an Awkward string layout with 64-bit offsets.
                offsets = ak.index.Index64(layout.offsets.data)
                strings = ak.Array(ak.contents.ListOffsetArray(offsets, layout.content, parameters=layout.parameters))
                ids = encoder.encode_batch(strings)
                endings = np.full((len(text_batch), 1), wrapped.eos_token_id, dtype=np.uint32)
                with_eos = ak.concatenate((ids, endings), axis=1)
                token_ids = ak.to_arrow(with_eos, extensionarray=False).cast(pa.list_(pa.int32()))
                mask = pa.array(np.ones(len(token_ids.values), dtype=np.int8))
                attention_mask = pa.ListArray.from_arrays(token_ids.offsets, mask)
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
