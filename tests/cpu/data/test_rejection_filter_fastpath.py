#!/usr/bin/env python
"""The Arrow proof behind the rejected-row fast path, and the single-process skip at tokenization's filter seam."""

import hashlib

import pyarrow as pa
import pytest
from datasets import Dataset

from halo.data.pipeline import rejected_rows
from halo.data.pipeline.rejected_rows import all_rows_valid, is_valid_example, should_skip_rejection_filter
from halo.data.preprocessed import tokenization
from halo.data.preprocessed.metadata import PreprocessingConfig
from halo.data.preprocessed.tokenization import _drop_rejected_rows


@pytest.fixture(autouse=True)
def _isolated_datasets_cache(tmp_path, monkeypatch):
    monkeypatch.setenv("HF_DATASETS_CACHE", str(tmp_path / "hf_datasets"))


def _dataset(input_ids: list, attention_mask: list | None = None) -> Dataset:
    columns = {"input_ids": input_ids}
    if attention_mask is not None:
        columns["attention_mask"] = attention_mask
    return Dataset.from_dict(columns)


def _rows(dataset: Dataset) -> list[tuple[list[int], list[int]]]:
    return [(row["input_ids"], row["attention_mask"]) for row in dataset]


def _kept(dataset: Dataset) -> list[tuple[list[int], list[int]]]:
    return [row for row in _rows(dataset) if is_valid_example({"input_ids": row[0], "attention_mask": row[1]})]


def _digest(rows: list[tuple[list[int], list[int]]]) -> str:
    return hashlib.sha256(repr(rows).encode()).hexdigest()


def _drop(tokenized: Dataset) -> Dataset:
    config = PreprocessingConfig(model_name_or_path="fake/model", mode="text", max_length=16, num_proc=1)
    return _drop_rejected_rows(
        tokenized,
        config,
        "train",
        stage="tokenization",
        cause="a test row that is not trainable",
        context="tokenization of 'train'",
    )


def test_all_rows_valid_matches_the_row_predicate():
    """Proven rows are exactly the kept rows; a mixed mask passes when some element is nonzero."""
    proven = [
        _dataset([[1], [2, 3]], [[1], [1, 1]]),
        _dataset([[1], [2, 3]], [[1], [0, 1]]),  # a padded real row: not all ones, still valid
        _dataset([[1], [2, 3]], [[1], [1, 0]]),
        _dataset([[1], [2]], [[True], [True]]),
        _dataset([[1], [2]]),  # no attention_mask behaves as None
    ]
    for dataset in proven:
        assert all_rows_valid(dataset)
        assert all(is_valid_example(row) for row in dataset)

    unproven = [
        _dataset([[1], [2]], [[0], [0]]),
        _dataset([[1], [2]], [[1], [0]]),
        _dataset([[1], []], [[1], [1]]),
        _dataset([None, [3]], [None, [1]]),
        _dataset([], []),
        Dataset.from_dict({"input_ids": [1, 2], "attention_mask": [1, 1]}),  # not a list column
    ]
    for dataset in unproven:
        assert not all_rows_valid(dataset)


def test_all_rows_valid_never_vouches_for_a_rejected_row():
    """Regardless of shape, a True proof means the original row predicate keeps every row."""
    id_options = ([[1]], [[1, 2]], [[]], [None], [[0]])
    mask_options = ([[1]], [[0, 1]], [[0]], [[]], [None])
    for input_ids in id_options:
        for attention_mask in mask_options:
            dataset = _dataset(input_ids, attention_mask)
            if all_rows_valid(dataset):
                assert all(is_valid_example(row) for row in dataset)


def test_all_rows_valid_falls_back_on_a_view():
    dataset = _dataset([[1], [2], [3]], [[1], [1], [1]])
    view = dataset.select([2, 0])
    assert view._indices is not None
    assert not all_rows_valid(view)


def test_all_rows_valid_falls_back_when_format_changes_visible_input_ids():
    dataset = _dataset([[1], [2, 3]], [[1], [1, 1]])

    def clear_input_ids(batch):
        return {**batch, "input_ids": [[] for _ in batch["input_ids"]]}

    transformed = dataset.with_transform(clear_input_ids)
    assert len(transformed.filter(is_valid_example)) == 0
    assert not all_rows_valid(transformed)

    projected = dataset.with_format(type=None, columns=["attention_mask"])
    assert "input_ids" not in projected[0]
    assert not all_rows_valid(projected)


def test_all_rows_valid_reads_every_chunk_and_honours_list_slices():
    """A later chunk's all-zero mask cannot hide behind an earlier valid one."""
    table = pa.concat_tables(
        [
            pa.table({"input_ids": pa.array([[1], [2]]), "attention_mask": pa.array([[1], [1]])}),
            pa.table({"input_ids": pa.array([[3], [4]]), "attention_mask": pa.array([[0], [1]])}),
        ]
    )
    assert not all_rows_valid(Dataset(table))

    # The last row is all zero while the child array continues with a nonzero value the slice excludes.
    masks = pa.array([[1], [0], [1]], type=pa.list_(pa.int64()))
    sliced = Dataset(pa.table({"input_ids": pa.array([[1], [1]]), "attention_mask": masks.slice(0, 2)}))
    assert [is_valid_example(row) for row in sliced] == [True, False]
    assert not all_rows_valid(sliced)


def test_skip_needs_a_single_process(monkeypatch):
    dataset = _dataset([[1], [2]], [[1], [1]])
    monkeypatch.setattr(rejected_rows, "launcher_global_world_size", lambda: 2)
    assert not should_skip_rejection_filter(dataset)
    monkeypatch.setattr(rejected_rows, "launcher_global_world_size", lambda: 1)
    assert should_skip_rejection_filter(dataset)


def test_drop_rejected_rows_skips_only_a_proven_split(monkeypatch):
    calls = []

    def recording_filter(dataset, filter_fn, **_kwargs):
        calls.append(len(dataset))
        return dataset.filter(filter_fn)

    monkeypatch.setattr(tokenization, "coordinated_filter", recording_filter)

    valid = _dataset([[1], [2, 3]], [[1], [0, 1]])
    before = _digest(_rows(valid))
    skipped = _drop(valid)
    assert calls == []
    assert skipped is valid
    assert _digest(_rows(skipped)) == before

    # A rejected row or an unproven shape keeps the real filter, whose rows and order are then preserved.
    cases = [
        (_dataset([[1], [2]], [[0], [1]]), [([2], [1])]),
        (_dataset([[1], []], [[1], [1]]), [([1], [1])]),
        (_dataset([[1], [2], [3]], [[1], [1], [1]]).select([2, 0]), [([3], [1]), ([1], [1])]),
    ]
    for dataset, expected in cases:
        calls.clear()
        filtered = _drop(dataset)
        assert calls == [len(dataset)]
        assert _rows(filtered) == expected
        assert _digest(_rows(filtered)) == _digest(_kept(dataset))


def test_drop_rejected_rows_keeps_the_filter_for_a_multi_process_launch(monkeypatch):
    monkeypatch.setattr(rejected_rows, "launcher_global_world_size", lambda: 2)
    calls = []

    def recording_filter(dataset, filter_fn, **_kwargs):
        calls.append(len(dataset))
        return dataset.filter(filter_fn)

    monkeypatch.setattr(tokenization, "coordinated_filter", recording_filter)
    dataset = _dataset([[1], [2]], [[1], [1]])
    kept = _drop(dataset)
    assert calls == [2]
    assert _rows(kept) == _rows(dataset)


def test_drop_rejected_rows_still_refuses_an_all_rejected_split(monkeypatch):
    calls = []

    def recording_filter(dataset, filter_fn, **_kwargs):
        calls.append(len(dataset))
        return dataset.filter(filter_fn)

    monkeypatch.setattr(tokenization, "coordinated_filter", recording_filter)
    with pytest.raises(ValueError, match="Every example in the 'train' split was dropped"):
        _drop(_dataset([[1], [2]], [[0], [0]]))
    assert calls == [2]


def test_drop_rejected_rows_accepts_a_claim_only_when_every_row_is_valid(monkeypatch):
    """The skip is data-shaped, not call-shaped: one rejected row in a large split takes the filter."""
    calls = []

    def recording_filter(dataset, filter_fn, **_kwargs):
        calls.append(len(dataset))
        return dataset.filter(filter_fn)

    monkeypatch.setattr(tokenization, "coordinated_filter", recording_filter)
    input_ids = [[index + 1] for index in range(1000)]
    masks = [[1] for _ in input_ids]
    masks[-1] = [0]
    dataset = _dataset(input_ids, masks)
    kept = _drop(dataset)
    assert calls == [1000]
    assert _rows(kept) == [([index + 1], [1]) for index in range(999)]


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
