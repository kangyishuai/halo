"""Pin the optional encoder's lifetime, PID/thread scope, failed-build fallback, and ordered writer."""

import gc
import threading
from types import SimpleNamespace

import pytest

from halo.data.preprocessed import overlap_text as overlap

CONFIG = SimpleNamespace(mode="text", pack_sequences=True, append_eos=True, train_on_completions_only=False)


class Tokenizer:
    """A weak-referenceable tokenizer stand-in."""

    def __init__(self):
        self.backend_tokenizer = SimpleNamespace(to_str=lambda: "snapshot")


@pytest.fixture(autouse=True)
def _enabled(monkeypatch):
    monkeypatch.setattr(overlap, "env_flag", lambda name: True)
    yield
    overlap._STATE.__dict__.clear()


def test_remember_tokenizer_holds_a_weak_reference_only():
    tokenizer = Tokenizer()
    overlap.remember_tokenizer(tokenizer, CONFIG)
    ref = overlap._STATE.want[1]
    del tokenizer
    gc.collect()
    assert ref() is None


def test_request_is_scoped_to_its_pid_and_thread(monkeypatch, tmp_path):
    tokenizer = Tokenizer()
    path = tmp_path / "input.parquet"
    path.write_bytes(b"")
    overlap.remember_tokenizer(tokenizer, CONFIG)
    built = []
    monkeypatch.setattr(overlap, "_prepare", lambda source: built.append(source) or object())
    stored_pid = overlap._STATE.want[0]
    monkeypatch.setattr(overlap.os, "getpid", lambda: stored_pid + 1)
    with overlap.during_load(path):
        assert built == []
    overlap.remember_tokenizer(tokenizer, CONFIG)
    seen = []
    worker = threading.Thread(target=lambda: seen.append(getattr(overlap._STATE, "want", None)))
    worker.start()
    worker.join()
    assert seen == [None]


@pytest.mark.parametrize("failure", ["snapshot", "build"])
def test_optional_build_failure_still_reads(monkeypatch, tmp_path, failure):
    tokenizer = Tokenizer()
    overlap.remember_tokenizer(tokenizer, CONFIG)
    if failure == "snapshot":
        tokenizer.backend_tokenizer.to_str = lambda: (_ for _ in ()).throw(RuntimeError(failure))
    else:
        monkeypatch.setattr(overlap, "_prepare", lambda source: (_ for _ in ()).throw(RuntimeError(failure)))
    path = tmp_path / "input.parquet"
    path.write_bytes(b"")
    ran = []
    with overlap.during_load(path):
        ran.append("read")
    assert ran == ["read"]
    assert overlap.take_encoder(tokenizer) is None


def test_writer_runs_in_batch_order_and_finishes_before_return(monkeypatch):
    values = [[1], [2], [3]]
    monkeypatch.setattr(overlap, "batched_text", lambda ak, texts: iter(values))
    events = []

    def writer(ids):
        events.append(("start", ids))
        events.append(("end", ids))
        return ids

    encoder = SimpleNamespace(encode_batch=lambda batch: batch)
    assert overlap.write_ordered(None, encoder, None, writer) == values
    assert events == [(kind, ids) for ids in values for kind in ("start", "end")]


def test_earlier_writer_failure_is_raised_with_the_encoder_failure_as_cause(monkeypatch):
    monkeypatch.setattr(overlap, "batched_text", lambda ak, texts: iter([[1], [2], [3]]))

    def encode_batch(batch):
        if batch == [3]:
            raise ValueError("encode failed")
        return batch

    def writer(ids):
        if ids == [2]:
            raise RuntimeError("write failed")
        return ids

    encoder = SimpleNamespace(encode_batch=encode_batch)
    with pytest.raises(RuntimeError, match="write failed") as caught:
        overlap.write_ordered(None, encoder, None, writer)
    assert isinstance(caught.value.__cause__, ValueError)

if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
