"""The fast compatibility check and its single-thread counterpart make identical decisions."""

import pyarrow as pa
import pyarrow.compute as pc
import pytest

from halo.data.preprocessed.arrow_text import _NEW_UNICODE, _needs_configured_tokenizer


@pytest.mark.parametrize("kind", [pa.string(), pa.large_string()])
@pytest.mark.parametrize("index", [None, 0, 1023, 1024, 1777, 1778, 4095, 4096, 6339])
def test_parallel_guard_covers_all_rows(kind, index):
    safe = "東京 café 0\x00👋"
    values = [safe] * 6340
    if index is not None:
        values[index] = "東京" + chr(0x11DE0) + "!"
    full = pa.chunked_array([[chr(0x11DE0), *values[:1778]], values[1778:], [chr(0x1FA89)]], type=kind)
    sliced = full.slice(1, len(values))
    expected = pc.any(pc.match_substring_regex(sliced, _NEW_UNICODE)).as_py()
    assert expected is (index is not None)
    assert _needs_configured_tokenizer(sliced) == expected


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
