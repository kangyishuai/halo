"""Exercise the opt-in direct text reader without a remote dataset."""

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from halo.data.sources.loading import _read_local_text_parquet, load_dataset_from_source


@pytest.mark.cpu
@pytest.mark.parametrize("kind", [pa.string(), pa.large_string()])
def test_direct_text_preserves_rows_across_groups(tmp_path, monkeypatch, kind):
    path = tmp_path / "documents.parquet"
    values = ["empty follows", "", "a\x00b", "中文", "e\u0301", "a\n b", "😀"] * 400
    table = pa.table({"id": [str(i) for i in range(len(values))], "text": pa.array(values, type=kind)})
    pq.write_table(table, path, row_group_size=331)
    monkeypatch.setenv("HALO_DIRECT_TEXT_PARQUET", "yes")
    data = load_dataset_from_source(str(path))
    assert list(data) == ["train"]
    assert data["train"].data.table.to_pydict() == table.to_pydict()


@pytest.mark.cpu
@pytest.mark.parametrize("data", [{"text": ["x", None]}, {"text": [0, 1]}, {"other": ["a"]}, {"text": []}])
def test_unsupported_local_text_returns_none(tmp_path, data):
    path = tmp_path / "other.parquet"
    pq.write_table(pa.table(data), path)
    assert _read_local_text_parquet(str(path)) is None


@pytest.mark.cpu
def test_protect_dataset_metadata(tmp_path):
    path = tmp_path / "features.parquet"
    table = pa.table({"text": ["alpha"]}).replace_schema_metadata({b"source": b"retain"})
    pq.write_table(table, path)
    assert _read_local_text_parquet(str(path)) is None


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
