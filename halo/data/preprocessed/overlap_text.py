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
