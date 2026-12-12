"""Pluggable text→ids backend for dataset tokenization: ``hf`` (default), or ``gigatoken`` (optional extra), a proxy
encoding through gigatoken's Rust encoder after verifying on a probe set that both produce identical ids."""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Any, Literal, get_args

if TYPE_CHECKING:
    from transformers import PreTrainedTokenizer

try:
    import gigatoken
except ImportError:
    gigatoken = None

logger = logging.getLogger(__name__)

TokenizerBackend = Literal["hf", "gigatoken"]
TOKENIZER_BACKENDS: tuple[str, ...] = get_args(TokenizerBackend)

_PROBE_TEXTS = (
    "The quick brown fox jumps over the lazy dog. 12345",
    "Ünïcodé — em—dashes… “quotes” and emoji 🚀🔥",
    "def f(x):\n\treturn x * 2  # comment\n\n\n   trailing   spaces   ",
)
# Cap the special-token join probe (a tokenizer can declare hundreds of specials).
_MAX_SPECIAL_TOKEN_PROBES = 8
# Shorter than every probe, so the comparison truncates; production paths encode with truncation=True.
_TRUNCATION_PROBE_LENGTH = 4


def _rebuild_proxy(tokenizer: Any) -> GigatokenTokenizerProxy:
    """Unpickle hook: recreate the proxy with the Rust backend dropped (rebuilt lazily)."""
    proxy = GigatokenTokenizerProxy.__new__(GigatokenTokenizerProxy)
    object.__setattr__(proxy, "_wrapped", tokenizer)
    object.__setattr__(proxy, "_compat", None)
    object.__setattr__(proxy, "_raw_encoder", None)
    return proxy


class GigatokenTokenizerProxy:
    """Stand-in for an HF tokenizer encoding via gigatoken. Only ``__call__`` reaches Rust; ``__class__`` reports the
    wrapped type so ``isinstance`` checks behave. The backend is dropped on pickling and rebuilt lazily in map
    workers."""

    def __init__(self, tokenizer: PreTrainedTokenizer) -> None:
        if gigatoken is None:
            raise ImportError(
                "tokenizer_backend='gigatoken' requires the gigatoken package. "
                "Install the extra: uv pip install 'halo[gigatoken]'."
            )
        object.__setattr__(self, "_wrapped", tokenizer)
        object.__setattr__(self, "_compat", gigatoken.Tokenizer(tokenizer).as_hf())
        object.__setattr__(self, "_raw_encoder", None)

    def __call__(self, text: Any = None, **kwargs: Any) -> Any:
        if self._compat is None:
            object.__setattr__(self, "_compat", gigatoken.Tokenizer(self._wrapped).as_hf())
        return self._compat(text, **kwargs)

    @property
    def wrapped_tokenizer(self) -> PreTrainedTokenizer:
        return self._wrapped

    def raw_text_encoder(self):
        """Return the native encoder after the raw-text equivalence probes pass."""
        if self._raw_encoder is None:
            raw = _verified_raw_text_encoder(self._wrapped)
            object.__setattr__(self, "_raw_encoder", raw if raw is not None else False)
        return None if self._raw_encoder is False else self._raw_encoder

    def encode_raw_text_batch(self, texts: list[str]) -> list[list[int]] | None:
        """Encode plain documents, or decline native batching when its token IDs differ."""
        encoder = self.raw_text_encoder()
        return None if encoder is None else encoder.encode_batch(texts).to_list()

    @property  # type: ignore[misc]
    def __class__(self) -> type:
        return type(self._wrapped)

    def __getattr__(self, name: str) -> Any:
        if name in ("_wrapped", "_compat", "_raw_encoder"):
            raise AttributeError(name)
        return getattr(self._wrapped, name)

    def __setattr__(self, name: str, value: Any) -> None:
        if name in ("_wrapped", "_compat", "_raw_encoder"):
            object.__setattr__(self, name, value)
        else:
            setattr(self._wrapped, name, value)

    def __len__(self) -> int:
        return len(self._wrapped)

    def __reduce__(self):
        return (_rebuild_proxy, (self._wrapped,))


def _equivalence_probes(tokenizer: PreTrainedTokenizer) -> list[str]:
    probes = list(_PROBE_TEXTS)
    special_tokens = [tok for tok in tokenizer.all_special_tokens if isinstance(tok, str)]
    if special_tokens:
        probes.append(" text between ".join(special_tokens[:_MAX_SPECIAL_TOKEN_PROBES]))
    if getattr(tokenizer, "chat_template", None):
        try:
            probes.append(
                tokenizer.apply_chat_template(
                    [
                        {"role": "user", "content": "backend probe?"},
                        {"role": "assistant", "content": "backend probe."},
                    ],
                    tokenize=False,
                )
            )
        except Exception as exc:  # a template needing extra kwargs is not a backend defect
            logger.debug("Skipping chat-template equivalence probe (render failed: %s)", exc)
    return probes


def _verify_backend_equivalence(tokenizer: PreTrainedTokenizer, proxy: GigatokenTokenizerProxy) -> None:
    """Raise if the proxy and the HF tokenizer disagree on any probe's token IDs, untruncated or truncated."""
    for text in _equivalence_probes(tokenizer):
        for add_special_tokens in (False, True):
            for extra in ({}, {"truncation": True, "max_length": _TRUNCATION_PROBE_LENGTH}):
                expected = tokenizer(text, add_special_tokens=add_special_tokens, **extra)["input_ids"]
                actual = list(proxy(text, add_special_tokens=add_special_tokens, **extra)["input_ids"])
                if expected != actual:
                    raise ValueError(
                        f"gigatoken backend diverges from the HF tokenizer "
                        f"({tokenizer.name_or_path}) on probe {text[:60]!r} "
                        f"(add_special_tokens={add_special_tokens}, {extra or 'untruncated'}): "
                        f"{expected[:10]}... != {actual[:10]}... "
                        f"This tokenizer is not gigatoken-compatible; use tokenizer_backend='hf'."
                    )


def resolve_tokenizer_backend(tokenizer: PreTrainedTokenizer, backend: str) -> PreTrainedTokenizer:
    """Return the tokenizer to encode with under ``backend`` ("hf" passes through)."""
    if backend == "hf":
        return tokenizer
    if backend != "gigatoken":
        raise ValueError(f"Unknown tokenizer_backend {backend!r}; expected one of {TOKENIZER_BACKENDS}.")
    # type(), not isinstance(): the proxy spoofs __class__ to the wrapped type.
    if type(tokenizer) is GigatokenTokenizerProxy:
        return tokenizer
    proxy = GigatokenTokenizerProxy(tokenizer)
    _verify_backend_equivalence(tokenizer, proxy)
    logger.info("Tokenizing with the gigatoken backend (IDs verified against %s).", tokenizer.name_or_path)
    return proxy


def _verified_raw_text_encoder(tokenizer: PreTrainedTokenizer, encoder=None):
    probes = _equivalence_probes(tokenizer)
    expected = [tokenizer(text, add_special_tokens=False, truncation=False)["input_ids"] for text in probes]
    try:
        if encoder is None:
            encoder = gigatoken.Tokenizer(tokenizer.backend_tokenizer)
        verified = encoder.encode_batch(probes).to_list() == expected
    except (AttributeError, TypeError, ValueError, RuntimeError) as exc:
        logger.warning("Gigatoken raw-text batch probe failed (%s); using per-document encoding.", type(exc).__name__)
        return None
    if not verified:
        logger.warning("Gigatoken raw-text batch IDs differ; using per-document encoding.")
        return None
    return encoder


def resolve_arrow_raw_encoder(tokenizer: PreTrainedTokenizer, prepared=None):
    """Verify and resolve an encoder for an immediate plain-text Arrow bake."""
    if type(tokenizer) is GigatokenTokenizerProxy:
        return tokenizer.raw_text_encoder()
    if gigatoken is None:
        raise ImportError(
            "tokenizer_backend='gigatoken' requires the gigatoken package. "
            "Install the extra: uv pip install 'halo[gigatoken]'."
        )
    encoder = prepared if prepared is not None else gigatoken.Tokenizer(tokenizer)
    _verify_backend_equivalence(tokenizer, encoder.as_hf())
    logger.info("Tokenizing with the gigatoken backend (IDs verified against %s).", tokenizer.name_or_path)
    return _verified_raw_text_encoder(tokenizer, encoder)


def install_processor_backend(processor: Any, backend: str) -> Any:
    """Install the ``backend`` tokenizer as ``processor.tokenizer`` on a VLM processor, which tokenizes internally."""
    if backend == "hf":
        return processor
    tokenizer = getattr(processor, "tokenizer", None)
    if tokenizer is None:
        raise ValueError(f"tokenizer_backend={backend!r} requires a processor with a .tokenizer attribute.")
    processor.tokenizer = resolve_tokenizer_backend(tokenizer, backend)
    return processor


def resolve_native_batch_encode(tokenizer: PreTrainedTokenizer):
    """The backend's batch encoder when the tokenizer keeps the plain ``TokenizersBackend`` encode semantics, else
    ``None``. A subclass overriding ``__call__``, ``_encode_plus`` or ``_batch_encode_plus`` may apply its own
    semantics (CodeLlama's fill-in-the-middle split), which the native path would bypass."""
    from transformers.tokenization_utils_tokenizers import TokenizersBackend  # noqa: PLC0415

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
