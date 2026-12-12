"""Parallel reader for one flat UTF-8 column. Fall back to Arrow on unfamiliar page encodings."""

import ctypes
import functools
import os
import struct
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

LIMIT = 768 << 20


@functools.lru_cache(maxsize=1)
def checked_helpers():
    if sys.byteorder != "little":
        raise ValueError("Use Arrow on this platform")
    src = Path(__file__).with_name("layout.c")
    with tempfile.TemporaryDirectory(prefix="halo-layout-") as scratch:
        lib_path = Path(scratch) / "rows.so"
        subprocess.run(
            ["cc", "-O3", "-std=c11", "-shared", "-fPIC", str(src), "-o", str(lib_path)],
            check=True,
            capture_output=True,
            timeout=12,
        )
        lib = ctypes.CDLL(str(lib_path))
    ptr = ctypes.c_void_p
    lib.unpack_plain.argtypes = [ptr, ctypes.c_size_t, ctypes.c_size_t, ptr, ptr]
    lib.unpack_plain.restype = ctypes.c_int
    return lib


class PageHeader:
    """Read small bounded Thrift Compact PageHeaders only. Reject all unfamiliar encodings."""

    def __init__(self, buf):
        self.buf = memoryview(buf).cast("B")
        self.pos = 0

    def byte(self):
        b = self.buf[self.pos]
        self.pos += 1
        return b

    def var(self):
        x = 0
        for shift in range(0, 64, 7):
            c = self.byte()
            x |= (c & 127) << shift
            if c < 128:
                return x
        raise ValueError("oversized field")

    def signed(self):
        v = self.var()
        return (v >> 1) ^ -(v & 1)

    def fields(self, depth=0):
        if depth > 3:
            raise ValueError("deep page header")
        last = 0
        out = {}
        for _ in range(48):
            code = self.byte()
            if not code:
                return out
            field = last + (code >> 4) if code >> 4 else self.signed()
            if field in out or field <= 0:
                raise ValueError("invalid field")
            last = field
            tag = code & 15
            if tag in (4, 5, 6):
                v = self.signed()
            elif tag in (1, 2):
                v = tag == 1
            elif tag == 8:
                length = self.var()
                self.pos += length
                if self.pos > len(self.buf):
                    raise ValueError("header too large")
                v = None
            elif tag == 12:
                v = self.fields(depth + 1)
            else:
                raise ValueError("unsupported page field")
            out[field] = v
        raise ValueError("too many fields")


def pages(path, info, level):
    """A dictionary prefix is read by the native Arrow parser. Only ordinary V1 PLAIN pages are split."""
    pos = info.data_page_offset
    start = info.dictionary_page_offset if info.has_dictionary_page else pos
    stop = start + info.total_compressed_size
    if not (4 <= start <= pos < stop <= os.stat(path).st_size and level in (0, 1)):
        raise ValueError("bounds")
    tasks = []
    count = 0
    prefix = 0
    total = 0
    with open(path, "rb") as f:
        while pos < stop:
            if count >= info.num_values or len(tasks) >= 4096:
                raise ValueError("many pages")
            f.seek(pos)
            head = PageHeader(f.read(min(65536, stop - pos)))
            m = head.fields()
            if m.get(1) != 0 or set(m) != {1, 2, 3, 5} or not isinstance(m.get(5), dict):
                raise ValueError("unsupported header")
            d = m[5]
            rows = d[1]
            mode = d[2]
            raw = m[2]
            size = m[3]
            if not all(type(v) is int for v in (rows, mode, raw, size)) or not (
                0 < rows <= 1_000_000 and 0 < size <= 64 * 1024**2 and 0 < raw <= 64 * 1024**2
            ):
                raise ValueError("page too large")
            total += raw
            if total > LIMIT:
                raise ValueError("large input")
            pos += head.pos
            if pos + size > stop:
                raise ValueError("truncated page")
            if mode in (2, 8) and info.has_dictionary_page and not tasks:
                prefix += rows
            elif mode == 0 and (not level or d[3] == 3):
                tasks.append((pos, size, raw, rows, level))
            else:
                raise ValueError("encoding")
            pos += size
            count += rows
    if pos != stop or count != info.num_values or len(tasks) < 2 or prefix > 16384:
        raise ValueError("size or count")
    return prefix, tasks


def convert(lib, handle, entry):
    pos, size, raw, rows, level = entry
    payload = pa.Codec("snappy").decompress(handle.slice(pos, size), decompressed_size=raw)
    if level:
        (n,) = struct.unpack_from("<I", payload)
        if n > 8 or n + 4 > raw:
            raise ValueError("definition levels")
        levels = PageHeader(payload.slice(4, n))
        if levels.var() != rows * 2 or levels.byte() != 1 or levels.pos != n:
            raise ValueError("missing values")
        payload = payload.slice(4 + n)
    if payload.size < 4 * rows:
        raise ValueError("truncated strings")
    offsets = np.empty(rows + 1, dtype=np.int32)
    values = pa.allocate_buffer(payload.size - 4 * rows)
    code = lib.unpack_plain(payload.address, payload.size, rows, offsets.ctypes.data, values.address)
    if code:
        raise ValueError("invalid strings")
    result = pa.Array.from_buffers(pa.string(), rows, [None, pa.py_buffer(offsets), values])
    result.validate(full=True)
    return result


def load(path, workers):
    with pq.ParquetFile(path) as parquet:
        schema = parquet.schema_arrow
        if parquet.num_row_groups != 1 or tuple(schema.names) not in (("text",), ("id", "text"), ("text", "id")):
            raise ValueError("schema")
        if schema.metadata or any(f.metadata or not pa.types.is_string(f.type) for f in schema):
            raise ValueError("schema properties")
        j = schema.get_field_index("text")
        rg = parquet.metadata.row_group(0)
        info = rg.column(j)
        if (
            info.physical_type != "BYTE_ARRAY"
            or info.compression != "SNAPPY"
            or not 0 < rg.total_byte_size <= LIMIT
            or parquet.schema.column(j).max_repetition_level
        ):
            raise ValueError("type")
        prefix, tasks = pages(path, info, parquet.schema.column(j).max_definition_level)
        lib = checked_helpers()
        workers = min(workers, max(1, (128 << 20) // max(entry[2] for entry in tasks)))
        with pa.memory_map(str(path), "r") as src:
            data = src.read_buffer()
            with ThreadPoolExecutor(max_workers=workers) as pool:
                worker = functools.partial(convert, lib, data)
                futures = [pool.submit(worker, k) for k in tasks]
                pieces = []
                if prefix:
                    batch = next(parquet.iter_batches(batch_size=prefix, columns=["text"], use_threads=False))
                    if len(batch) != prefix or batch.column(0).null_count:
                        raise ValueError("invalid prefix")
                    pieces.append(batch.column(0))
                keys = parquet.read(columns=["id"], use_threads=False).column("id") if "id" in schema.names else None
                pieces.extend(job.result() for job in futures)
        texts = pa.chunked_array(pieces)
        table = pa.Table.from_arrays([texts if k == "text" else keys for k in schema.names], schema=schema)
        if len(table) != info.num_values or table.nbytes > LIMIT or any(col.null_count for col in table.columns):
            raise ValueError("input changed")
        return table


def try_read(path):
    try:
        available = len(os.sched_getaffinity(0))
        return load(path, min(available, 8))
    except (
        pa.ArrowInvalid,
        pa.ArrowNotImplementedError,
        ValueError,
        OverflowError,
        RuntimeError,
        KeyError,
        AttributeError,
        TypeError,
        IndexError,
        struct.error,
        OSError,
        subprocess.SubprocessError,
        StopIteration,
    ):
        return None
