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


def test_prepared_encoder_is_single_use(monkeypatch, tmp_path):
    tokenizer = Tokenizer()
    built = object()
    monkeypatch.setattr(overlap, "_prepare", lambda data: built)
    path = tmp_path / "local.parquet"
    path.touch()
    overlap.remember_tokenizer(tokenizer, CONFIG)
    with overlap.during_load(path):
        pass
    assert overlap.take_encoder(tokenizer) is built
    assert overlap.take_encoder(tokenizer) is None


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
