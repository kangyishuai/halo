"""CPU tests for the parallel Parquet page reader.

The opt-in reader covers a narrow envelope. Every accepted file must produce
exactly Arrow's default table; anything else must return None so the caller
keeps Arrow's result.
"""

import shutil
import time

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from halo.data.sources import parallel_pages


@pytest.fixture(autouse=True)
def _cpu_limit(monkeypatch):
    monkeypatch.setattr(parallel_pages.os, "sched_getaffinity", lambda pid: {0, 1}, raising=False)


requires_cc = pytest.mark.skipif(shutil.which("cc") is None, reason="optional C compiler is unavailable")


ROWS = 2000
TEXTS = [f"shared-prefix-{i % 7}-{i} " + ("中文" if i % 3 else "e\u0301") + "x" * 80 for i in range(ROWS)]


def _write(path, table, **options):
    settings = {"compression": "snappy", "data_page_size": 4096, "write_batch_size": 64}
    settings.update(options)
    pq.write_table(table, path, **settings)
    return path


def _fast(path, **kwargs):
    loaded = parallel_pages.load(path, **kwargs)
    assert loaded is not None
    assert loaded.equals(pq.read_table(path))
    return loaded


@requires_cc
def test_plain_pages_match_arrow(tmp_path):
    path = _write(tmp_path / "plain.parquet", pa.table({"text": TEXTS}), use_dictionary=False)
    loaded = _fast(path, workers=2)
    assert loaded.num_rows == ROWS
    assert loaded.column("text").to_pylist() == TEXTS


@requires_cc
def test_dictionary_prefix_matches_arrow(tmp_path):
    path = _write(
        tmp_path / "dictionary.parquet",
        pa.table({"text": TEXTS}),
        dictionary_pagesize_limit=2048,
    )
    _fast(path, workers=2)


@requires_cc
def test_optional_id_column_and_order(tmp_path):
    table = pa.table({"id": [str(i) for i in range(ROWS)], "text": TEXTS})
    for order in (["text", "id"], ["id", "text"]):
        path = _write(tmp_path / f"columns-{order[0]}.parquet", table.select(order), use_dictionary=False)
        assert _fast(path, workers=2).schema.names == order


def test_unsupported_inputs_return_none(tmp_path):
    rows = 300
    cases = {
        "zstd": (pa.table({"text": TEXTS[:rows]}), {"compression": "zstd"}),
        "gzip": (pa.table({"text": TEXTS[:rows]}), {"compression": "gzip"}),
        "extra-column": (pa.table({"text": TEXTS[:rows], "other": range(rows)}), {}),
        "large-string": (pa.table({"text": pa.array(TEXTS[:rows], type=pa.large_string())}), {}),
        "null-text": (pa.table({"text": [None if i % 2 else "x" for i in range(rows)]}), {}),
        "multi-row-group": (pa.table({"text": TEXTS[:rows]}), {"row_group_size": rows // 2}),
    }
    for name, (table, options) in cases.items():
        path = _write(tmp_path / f"{name}.parquet", table, **options)
        assert parallel_pages.try_read(path) is None, name
        assert pq.read_table(path).num_rows == rows, name


def test_missing_compiler_returns_none(tmp_path, monkeypatch):
    path = _write(tmp_path / "no-compiler.parquet", pa.table({"text": TEXTS}), use_dictionary=False)
    monkeypatch.setenv("PATH", "")
    helpers = getattr(parallel_pages, "checked_helpers", None)
    if hasattr(helpers, "cache_clear"):
        helpers.cache_clear()
    assert parallel_pages.try_read(path) is None


@requires_cc
def test_parallel_order_matches_arrow(tmp_path, monkeypatch):
    path = _write(tmp_path / "ordered.parquet", pa.table({"text": TEXTS}), use_dictionary=False)
    for workers in (1, 2, 4):
        assert _fast(path, workers=workers).column("text").to_pylist() == TEXTS

    real_convert = parallel_pages.convert
    calls = 0

    def delayed(lib, data, entry):
        nonlocal calls
        calls += 1
        time.sleep(0.03 if calls == 1 else 0.0)
        return real_convert(lib, data, entry)

    monkeypatch.setattr(parallel_pages, "convert", delayed)
    loaded = parallel_pages.try_read(path)
    assert loaded is not None and calls > 1
    assert loaded.column("text").to_pylist() == TEXTS


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
