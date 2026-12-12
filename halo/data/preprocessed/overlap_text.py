"""Overlap an immutable, optional text encoder with reading one local input."""

from __future__ import annotations

import logging
import os
import weakref
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, contextmanager
from threading import local

from halo.env import env_flag

_STATE = local()
logger = logging.getLogger(__name__)


def remember_tokenizer(tokenizer, config):
    """Do not attach a model, future, or executor to a tokenizer that can be pickled."""
    _STATE.__dict__.clear()
    if (
        env_flag("HALO_OVERLAP_TEXT")
        and env_flag("HALO_ARROW_TEXT_BAKE")
        and env_flag("HALO_DIRECT_TEXT_PARQUET")
        and config.mode == "text"
        and config.pack_sequences
        and config.append_eos
        and not config.train_on_completions_only
        and hasattr(tokenizer, "backend_tokenizer")
    ):
        try:
            _STATE.want = (os.getpid(), weakref.ref(tokenizer))
        except TypeError:
            return


def _prepare(source):
    # Only a serialized snapshot crosses threads. Tokenizer wrappers are not thread-safe.
    import awkward  # noqa: F401, PLC0415
    import gigatoken  # noqa: PLC0415

    return gigatoken.Tokenizer.from_json(source)


@contextmanager
def during_load(path):
    """Join the background build before returning from input loading, even if reading fails."""
    request = _STATE.__dict__.pop("want", None)
    _STATE.__dict__.pop("ready", None)
    if not request or request[0] != os.getpid() or not str(path).endswith(".parquet") or not os.path.isfile(path):
        yield
        return
    tok = request[1]()
    if tok is None:
        yield
        return
    with ExitStack() as stack:
        try:
            serialized = tok.backend_tokenizer.to_str()
            pool = stack.enter_context(ThreadPoolExecutor(max_workers=1))
            job = pool.submit(_prepare, serialized)
        except Exception as error:
            logger.debug("Cannot start optional encoder build: %s", type(error).__name__)
            yield
            return
        yield
        try:
            encoder = job.result()
        except Exception as error:  # Optional work must not veto an otherwise valid input load.
            logger.debug("Cannot prebuild native text encoder: %s", type(error).__name__)
            return
    _STATE.ready = (request, serialized, encoder)


def take_encoder(tokenizer):
    """A slot can be used only by its creator and only once. Revalidate settings at use."""
    entry = _STATE.__dict__.pop("ready", None)
    if entry:
        (pid, ref), snapshot, encoder = entry
        if os.getpid() == pid and ref() is tokenizer:
            try:
                return encoder if tokenizer.backend_tokenizer.to_str() == snapshot else None
            except (AttributeError, TypeError, ValueError, RuntimeError, OSError, OverflowError):
                return None
    return None


def batched_text(ak, texts):
    """Bound intermediate copying by both row count and byte count."""
    pending = []
    rows = size = 0
    for chunk in texts.chunks:
        for k in range(0, len(chunk), 4_096):
            arr = ak.from_arrow(chunk.slice(k, 4_096), highlevel=False)
            offsets = ak.index.Index64(arr.offsets.data)
            value = ak.Array(ak.contents.ListOffsetArray(offsets, arr.content, parameters=arr.parameters))
            if pending and (rows + len(value) > 8_192 or size + value.nbytes > 48 * 1024**2):
                yield ak.concatenate(pending, axis=0) if len(pending) > 1 else pending[0]
                pending = []
                rows = size = 0
            pending.append(value)
            rows += len(value)
            size += value.nbytes
    if pending:
        yield ak.concatenate(pending, axis=0) if len(pending) > 1 else pending[0]


def write_ordered(ak, encoder, texts, writer):
    """One pending batch at most. The context always waits for the sole writer."""
    pending = None
    result = []
    with ThreadPoolExecutor(max_workers=1) as pool:
        try:
            for batch in batched_text(ak, texts):
                ids = encoder.encode_batch(batch)
                if pending is not None:
                    previous, pending = pending, None
                    result.append(previous.result())
                pending = pool.submit(writer, ids)
        except Exception as current:
            if pending is not None:
                try:
                    pending.result()
                except Exception as earlier:
                    raise earlier from current
            raise
        if pending is not None:
            result.append(pending.result())
    return result
