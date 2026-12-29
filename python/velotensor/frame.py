"""Compressed integer frames with explicit NumPy materialization."""
import operator
import sys
import weakref
import numpy as np

from ._core import FileBatches, Column, ColumnBuilder, join_columns, filter_columns, frame_bytes, extend_batch, read_columns


def _validated(data, encoding):
    if encoding not in ("packed", "delta"):
        raise ValueError("encoding must be 'packed' or 'delta'")
    if np.ma.isMaskedArray(data) and np.ma.is_masked(data):
        raise ValueError("masked input is unsupported")
    if isinstance(data, np.ndarray) and data.dtype == np.int64 and data.ndim == 1 and data.flags.c_contiguous and data.flags.aligned:
        return data
    if hasattr(data, "__arrow_c_array__"):
        import pyarrow as pa
        arrow = pa.array(data)
        if arrow.type != pa.int64() or arrow.null_count:
            raise ValueError("expected null-free Arrow int64")
        data = arrow.to_numpy(zero_copy_only=True)
    if isinstance(data, memoryview) and data.ndim == 1 and data.c_contiguous and data.format in ("q", "l") and data.itemsize == 8:
        data = np.frombuffer(data, dtype=np.int64)
    x = np.asarray(data)
    if x.ndim != 1 or (x.size and x.dtype.kind not in "iu"):
        raise TypeError("expected a one-dimensional integer column")
    if x.dtype == np.uint64 and x.size and int(x.max()) > np.iinfo(np.int64).max:
        raise OverflowError("value outside signed int64")
    return np.require(x, dtype=np.int64, requirements=["C", "A"])


def _column(data, encoding):
    return Column(_validated(data, encoding), encoding == "delta")


def file_batches(paths):
    """Iterate ordered NumPy batches from equal-length native int64 files."""
    return FileBatches(list(paths.items()))


def _scan(cached, uncached):
    if cached is True and uncached:
        raise ValueError("cached=True conflicts with uncached=True")
    return uncached or cached is False


def _integer(value):
    if value is None or value is np.ma.masked:
        return None
    if isinstance(value, (float, np.floating)) and np.isnan(value):
        return None
    return operator.index(value)


def _index(i, n):
    i = operator.index(i)
    if i < 0:
        i += n
    if not 0 <= i < n:
        raise IndexError("row outside column")
    return i


class Series:
    def __init__(self, column):
        self._col = column

    def __len__(self):
        return len(self._col)

    @property
    def encoding(self):
        return self._col.encoding

    def to_numpy(self):
        data = self._col.values()
        mask = self._col.null_mask()
        return data if mask is None else np.ma.array(data, mask=mask, copy=False)

    @property
    def generation(self):
        return self._col.generation

    @property
    def cache_valid(self):
        return self._col.cache_valid

    def block_version(self, block):
        return self._col.block_version(operator.index(block))

    def recompute_exact(self, op="sum"):
        if op not in ("sum", "mean", "min", "max"):
            raise ValueError("unknown reduction")
        return getattr(self._col, op)(True)

    def set_item(self, row, value):
        """Edit this Series snapshot. Use frame.set_item for a frame edit."""
        self._col = self._col.edited(_index(row, len(self)), _integer(value))

    __setitem__ = set_item

    def append(self, value):
        self._col = self._col.edited(len(self), _integer(value))

    def min(self, *, cached=None, uncached=False):
        return self._col.min(_scan(cached, uncached))

    def max(self, *, cached=None, uncached=False):
        return self._col.max(_scan(cached, uncached))

    def sum(self, *, cached=None, uncached=False):
        return self._col.sum(_scan(cached, uncached))

    def mean(self, *, cached=None, uncached=False):
        return self._col.mean(_scan(cached, uncached))

    def rolling(self, window):
        return Rolling(self._col, window)


class Rolling:
    def __init__(self, col, window):
        self.col = col
        self.window = operator.index(window)
        if self.window < 1:
            raise ValueError("window must be positive")

    def mean(self):
        return self.col.rolling(self.window, False, 0)

    def std(self, ddof=1):
        if ddof < 0:
            raise ValueError("ddof must be nonnegative")
        return self.col.rolling(self.window, True, operator.index(ddof))


class DataFrame:
    def __init__(self, data, *, encodings=None):
        encodings = encodings or {}
        if encodings.keys() - data.keys():
            raise KeyError("encoding specified for unknown column")
        if not all(isinstance(k, str) for k in data):
            raise TypeError("column names must be strings")
        self._cols = {k: _column(v, encodings.get(k, "packed")) for k, v in data.items()}
        if len({len(c) for c in self._cols.values()}) > 1:
            raise ValueError("different column lengths")

    @classmethod
    def from_files(cls, files, *, encodings=None, rows_hint=0):
        """Read headerless native int64 columns in bounded parallel batches."""
        encodings = encodings or {}
        if encodings.keys() - files.keys():
            raise KeyError("unknown column")
        if not all(isinstance(k, str) for k in files):
            raise TypeError("column names must be strings")
        if any(v not in ("delta", "packed") for v in encodings.values()):
            raise ValueError("unknown encoding")
        if rows_hint < 0:
            raise ValueError("negative row hint")
        paths = [(path, encodings.get(k) == "delta") for k, path in files.items()]
        return cls._from_cols(dict(zip(files, read_columns(paths, rows_hint), strict=True)))

    @classmethod
    def from_batches(cls, batches, *, encodings=None, rows_hint=0):
        """Encode a stream of equal-schema integer mappings without concatenation."""
        encodings = encodings or {}
        rows_hint = operator.index(rows_hint)
        if rows_hint < 0:
            raise ValueError("rows_hint must be nonnegative")
        if isinstance(batches, FileBatches):
            names = batches.names
            if encodings.keys() - set(names):
                raise KeyError("encoding specified for unknown column")
            if any(v not in ("packed", "delta") for v in encodings.values()):
                raise ValueError("unknown encoding")
            cols = batches.compress([encodings.get(k) == "delta" for k in names], rows_hint)
            return cls._from_cols(dict(zip(names, cols, strict=True)))
        builders = None
        prefetch = (sys.implementation.name == "cpython"
                    and getattr(sys, "_is_gil_enabled", lambda: True)())
        iterator = iter(batches)
        end = object()
        batch = next(iterator, end)
        while batch is not end:
            if builders is None:
                if encodings.keys() - batch.keys():
                    raise KeyError("encoding specified for unknown column")
                if not all(isinstance(k, str) for k in batch):
                    raise TypeError("column names must be strings")
                builders = {k: ColumnBuilder(encodings.get(k) == "delta", rows_hint) for k in batch}
            if batch.keys() != builders.keys():
                raise ValueError("batch schema changed")
            length = None
            inputs = []
            for k in builders:
                x = _validated(batch[k], encodings.get(k, "packed"))
                if length is not None and len(x) != length:
                    raise ValueError("different column lengths")
                length = len(x)
                inputs.append(x)
            # Drop mapping references before probing ownership. Never advance a
            # producer while it can still overwrite a borrowed batch.
            del batch
            if inputs:
                del x
            if (prefetch and length and length >= 16384
                    and all(type(a) is np.ndarray and a.flags.owndata
                            and weakref.getweakrefcount(a) == 0
                            for a in inputs)):
                batch = extend_batch(list(builders.values()), inputs, iterator, end)
            else:
                extend_batch(list(builders.values()), inputs)
                del inputs
                batch = next(iterator, end)
        return cls._from_cols({k: b.finish() for k, b in (builders or {}).items()})

    @classmethod
    def _from_cols(cls, cols):
        frame = cls({})
        frame._cols = cols
        return frame

    def __len__(self):
        return len(next(iter(self._cols.values()), ()))

    def __getitem__(self, name):
        return Series(self._cols[name])

    @property
    def columns(self):
        return tuple(self._cols)

    @property
    def nbytes(self):
        return frame_bytes(list(self._cols.values()))

    def to_dict(self):
        return {k: self[k].to_numpy() for k in self.columns}

    def set_item(self, column, row, value):
        """Replace a cell atomically, preserving existing snapshots."""
        self._cols[column] = self._cols[column].edited(_index(row, len(self)), _integer(value))

    def append(self, row):
        """Append one mapping. Stage all columns before publishing."""
        if not self._cols or row.keys() != self._cols.keys():
            raise ValueError("expected the complete frame schema")
        n = len(self)
        self._cols = {k: col.edited(n, _integer(row[k])) for k, col in self._cols.items()}

    def filter(self, column, op, value):
        key = self._cols[column]
        rhs = operator.index(value)
        cols = filter_columns(list(self._cols.values()), key, op, rhs)
        return self._from_cols(dict(zip(self.columns, cols, strict=True)))

    def groupby(self, by):
        return GroupBy(self, by)

    def rolling(self, window):
        return FrameRolling(self, window)

    def join(self, other, on, how="inner", suffix="_right"):
        if how not in ("inner", "left"):
            raise ValueError("expected inner or left join")
        right = {k: c for k, c in other._cols.items() if k != on}
        names = list(self.columns) + [k + suffix if k in self._cols else k for k in right]
        if len(set(names)) != len(names):
            raise ValueError("join suffix produces duplicate columns")
        cols = join_columns(list(self._cols.values()), list(right.values()),
                            self._cols[on], other._cols[on], how == "left")
        return self._from_cols(dict(zip(names, cols, strict=True)))


class FrameRolling:
    def __init__(self, frame, window):
        self._windows = {k: frame[k].rolling(window) for k in frame.columns}

    def mean(self):
        return {k: r.mean() for k, r in self._windows.items()}

    def std(self, ddof=1):
        return {k: r.std(ddof) for k, r in self._windows.items()}


class GroupBy:
    def __init__(self, frame, by):
        self.frame = frame._from_cols(frame._cols.copy())
        self.by = by
        self.key = frame._cols[by]

    def agg(self, spec):
        """Return sorted NumPy columns for a mapping of name to aggregation."""
        if not spec or self.by in spec:
            raise ValueError("provide at least one non-key column")
        result = {}
        for name, op in spec.items():
            keys, values, counts = self.frame._cols[name].grouped(self.key, op)
            result[self.by] = np.asarray(keys, dtype=np.int64)
            if op == "mean":
                data = np.array([v/n if n else np.nan for v, n in zip(values, counts)], dtype=float)
            elif op == "count":
                data = np.asarray(counts, dtype=np.int64)
            else:
                try:
                    data = np.asarray(values, dtype=np.int64)
                except OverflowError:
                    data = np.asarray(values, dtype=object)
                if op in ("min", "max") and 0 in counts:
                    data = np.ma.array(data, mask=np.asarray(counts) == 0)
            result[name] = data
        return result


def groupby(frame, by):
    return frame.groupby(by)


def rolling(obj, window):
    return obj.rolling(window)
