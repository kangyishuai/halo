"""Exercise the opt-in Gemma asset and configuration boundary with no Hub access."""

import hashlib
from types import SimpleNamespace

import pytest
import tokenizers
import transformers

from halo.data.preprocessed import gemma_local


@pytest.fixture
def local_assets(tmp_path, monkeypatch):
    files = {"tokenizer.json": b"{}", "tokenizer_config.json": b"{}"}
    for key, data in files.items():
        (tmp_path / key).write_bytes(data)
    monkeypatch.setattr(gemma_local, "_ASSETS", {k: hashlib.sha256(v).hexdigest() for k, v in files.items()})
    monkeypatch.setattr(gemma_local, "load_direct", lambda path: path)
    monkeypatch.setenv("HALO_LOCAL_GEMMA", "1")
    monkeypatch.setattr(transformers, "__version__", "5.24.1")
    monkeypatch.setattr(tokenizers, "__version__", "0.23.1")
    return SimpleNamespace(model_name_or_path=tmp_path, mode="text", trust_remote_code=False)


def test_local_tokenizer_assets_must_match(local_assets):
    path = local_assets.model_name_or_path
    assert gemma_local.try_local_gemma(local_assets) == path
    special = path / "special_tokens_map.json"
    special.write_text("{}")
    assert gemma_local.try_local_gemma(local_assets) is None
    special.unlink()
    (path / "tokenizer.json").write_text("changed")
    assert gemma_local.try_local_gemma(local_assets) is None


@pytest.mark.parametrize("failure", ["disabled", "trust", "other", "version", "reader"])
def test_fallback(local_assets, monkeypatch, failure):
    if failure == "disabled":
        monkeypatch.delenv("HALO_LOCAL_GEMMA")
    if failure == "trust":
        local_assets.trust_remote_code = True
    if failure == "other":
        local_assets.mode = "chat"
    if failure == "version":
        monkeypatch.setattr(tokenizers, "__version__", "different")
    if failure == "reader":

        def fail(path):
            raise ValueError("unsupported asset")

        monkeypatch.setattr(gemma_local, "load_direct", fail)
    assert gemma_local.try_local_gemma(local_assets) is None

if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
