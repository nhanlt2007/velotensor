"""Compressed integer frames with explicit NumPy materialization."""
import operator
import numpy as np

from ._core import Column, ColumnBuilder, join_columns, filter_columns, frame_bytes, extend_batch


def _validated(data, encoding):
    if encoding not in ("packed", "delta"):
        raise ValueError("encoding must be 'packed' or 'delta'")
    if np.ma.isMaskedArray(data) and np.ma.is_masked(data):
        raise ValueError("masked input is unsupported")
    x = np.asarray(data)
    if x.ndim != 1 or (x.size and x.dtype.kind not in "iu"):
        raise TypeError("expected a one-dimensional integer column")
    if x.dtype == np.uint64 and x.size and int(x.max()) > np.iinfo(np.int64).max:
        raise OverflowError("value outside signed int64")
    return np.require(x, dtype=np.int64, requirements=["C", "A"])


def _column(data, encoding):
    return Column(_validated(data, encoding), encoding == "delta")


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

    def sum(self):
        return self._col.sum()

    def mean(self):
        return self._col.mean()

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
    def from_batches(cls, batches, *, encodings=None, rows_hint=0):
        """Encode a stream of equal-schema integer mappings without concatenation."""
        encodings = encodings or {}
        rows_hint = operator.index(rows_hint)
        if rows_hint < 0:
            raise ValueError("rows_hint must be nonnegative")
        builders = None
        for batch in batches:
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
            extend_batch(list(builders.values()), inputs)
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
        self.frame = frame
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
