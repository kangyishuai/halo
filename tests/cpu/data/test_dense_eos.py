"""Differential checks on typed Arrow columns with real Awkward offsets."""

import numpy as np
import pyarrow as pa
import pytest

from halo.data.preprocessed.arrow_text import _ids_with_eos, _Ones, _pack_dense_ids


def test_eos_buffers_equal_reference_and_keep_slices():
    ak = pytest.importorskip("awkward")
    rng = np.random.default_rng(8144)
    masks = _Ones()
    retained = []
    for count in (1, 2, 7, 64, 513, 1024, 4):
        sizes = rng.integers(0, 100, count + 2)
        sizes[1] = 0
        positions = np.r_[0, np.cumsum(sizes)]
        data = rng.integers(0, 131072, int(positions[-1]), dtype=np.uint32)
        layout = ak.contents.ListOffsetArray(ak.index.Index64(positions), ak.contents.NumpyArray(data))
        for ids in (ak.Array(layout), ak.Array(layout)[1:-1]):
            for eos in (0, 97, 2**31 - 1):
                actual = _ids_with_eos(ak, ids, eos)
                reference = ak.concatenate((ids, np.full((len(ids), 1), eos, dtype=np.uint32)), axis=1)
                expected = ak.to_arrow(reference, extensionarray=False).cast(pa.list_(pa.int32()))
                assert actual.equals(expected)
                assert actual.type == pa.list_(pa.int32())
                actual.validate(full=True)
                mask = masks.mask(actual)
                mask.validate(full=True)
                assert mask.offsets.equals(actual.offsets)
                assert mask.type == pa.list_(pa.int8())
                assert not mask.values.buffers()[1].is_mutable
                retained.append(mask)
    for mask in retained:
        assert np.all(mask.values.to_numpy() == 1)


def test_eos_dense_bounds_and_legacy_layout():
    ak = pytest.importorskip("awkward")
    data = np.array([0, 1, 2, 2**31], dtype=np.uint32)
    for seq in ([0, 4], [0, 5], [-1, 2], [1, 3, 1], [3, 1, 4], []):
        assert _pack_dense_ids(np.asarray(seq), data, 1) is None
    assert _pack_dense_ids(np.array([0, 1]), data.astype(np.int64), 1) is None
    assert _pack_dense_ids(np.array([0, 1]), data.reshape(2, 2), 1) is None
    assert _pack_dense_ids(np.array([0, 1, 3]), data, 1).to_pylist() == [[0, 1], [1, 2, 1]]
    fallback = ak.Array([[1, 2], [], [2, 3]])
    assert _ids_with_eos(ak, fallback, 3).equals(pa.array([[1, 2, 3], [3], [2, 3, 3]], type=pa.list_(pa.int32())))


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
