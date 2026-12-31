"""Prepare train, validation and test tables for the five chronological targets."""

import hashlib

import numpy as np

from ..evaluation import candidates
from ..inputs import load
from . import history


# First validation block, training rows and positives, validation rows and positives.
SPLITS = {
    "ZhihuRec": (22, 277402, 73570, 152575, 43401),
    "MIND": (17, 613229, 23744, 259636, 11287),
    "Taobao": (17, 663495, 34677, 210521, 10877),
    "1M": (8, 327733, 258462, 93641, 73331),
    "100K": (8, 32308, 25145, 9217, 6526),
}


def _genres(flags, training_items):
    """Encode MovieLens genres as one sequence field with a distinct padding token."""
    flags = np.column_stack(flags)
    used = flags[np.unique(training_items)].any(axis=0)
    codes = np.where(used, used.cumsum(), 0)
    pad = int(used.sum()) + 1
    width = int(flags.sum(axis=1).max())
    groups = np.full((len(flags), width), pad, dtype=np.int32)
    for j, row in enumerate(flags):
        tags = codes[row > 0]
        groups[j, :len(tags)] = tags
    return groups, pad


def _fields(users, items, user_fields, item_fields, context, train):
    """Fit vocabularies on training rows. Reserve code zero for unseen values."""
    spec, columns, catalog = {}, [], {}

    def category(name, values, ids=None, *, item=False):
        seen = np.unique(values[train] if ids is None else values[ids[train]])
        if seen.min() < 0 or len(seen) >= 2**24:
            raise ValueError(f"Invalid category range for {name}")
        codes = np.zeros(int(values.max()) + 1, dtype=np.int32)
        codes[seen] = np.arange(1, len(seen) + 1)
        encoded = codes[values]
        index = len(columns)
        spec[name] = dict(type="categorical", vocab_size=len(seen) + 1, index=index)
        if item:
            catalog[index] = encoded
        columns.append(encoded if ids is None else encoded[ids])

    category("user_id", np.arange(int(users.max()) + 1), users)
    category("item_id", np.arange(int(items.max()) + 1), items, item=True)
    for name, values in user_fields.items():
        category(name, values, users)
    genres = []
    for name, values in item_fields.items():
        if name.startswith("genre_"):
            genres.append(values)
        else:
            category(name, values, items, item=True)
    for name, values in context.items():
        if name == "history_len":
            spec[name] = dict(type="numeric", index=len(columns))
            scale = np.log1p(max(1, int(values[train].max())))
            columns.append(np.log1p(values.astype(np.float64)) / scale)
        else:
            category(name, values)
    if genres:
        groups, pad = _genres(genres, items[train])
        indices = list(range(len(columns), len(columns) + groups.shape[1]))
        spec["genres"] = dict(type="sequence", index=indices,
                              encoder="MaskedAveragePooling", vocab_size=pad + 1)
        for values in groups.T:
            catalog[len(columns)] = values
            columns.append(values[items])

    offset = len(columns)
    for j, name in enumerate(history.NAMES):
        spec[name] = dict(type="numeric", index=offset + j)
    item_cols = list(catalog) + [offset + j for j in history.ITEM_COLUMNS]
    static = np.column_stack([v[:len(catalog[1])] for v in catalog.values()]).astype(np.float32)
    data = np.empty((len(items), offset + len(history.NAMES) + 1), dtype=np.float32)
    for j, column in enumerate(columns):
        data[:, j] = column
    return spec, item_cols, static, data


def prepare(name, root, refs):
    """Return model metadata, train and validation matrices, and test blocks.

    The last column of each matrix is the label. Each test block contains its
    reference, observed rows, raw candidate IDs and the item replacement table.
    """
    users, items, labels, ready, bounds, first, shift, user_fields, item_fields, context = (
        load(name, root, with_fields=True)
    )
    cut, *expected = SPLITS[name]
    start, end, test_start = bounds[1], bounds[cut], bounds[first]
    if len(refs) != len(bounds) - first - 1 or np.any(np.diff(bounds) <= 0):
        raise ValueError(f"{name}: unexpected block boundaries")
    spec, item_cols, static, data = _fields(
        users, items, user_fields, item_fields, context, slice(start, end)
    )
    meta = dict(dataset=name, spec=spec, item_cols=item_cols)
    train, valid = data[start:end], data[end:test_start]
    data[:, -1] = labels
    if ready is not None:
        # Delayed clicks count only if returned before the end of each split.
        train[:, -1] = ready[start:end] <= cut
        valid[:, -1] = ready[end:test_start] <= first
    if [len(train), int(train[:, -1].sum()), len(valid), int(valid[:, -1].sum())] != expected:
        raise ValueError(f"{name}: training or validation counts differ from the benchmark")

    rng = np.random.default_rng(42)
    dayparts = context["hour"] // 6
    offset = data.shape[1] - 1 - len(history.NAMES)
    tests = []
    # Block zero initializes history and contributes no supervised rows.
    for d in range(1, len(bounds) - 1):
        a, b = bounds[d:d + 2]
        chunk = data[a:b]
        features, item_history, counts = history.block(
            users, items, dayparts, labels, ready, bounds, d, len(static)
        )
        chunk[:, offset:-1] = features
        if not np.isfinite(chunk).all():
            raise ValueError(f"{name}: nonfinite values in block {d + shift}")
        if d < first:
            continue

        ref = refs[d - first]
        positive = chunk[:, -1] == 1
        expected_counts = (ref["block"], ref["n"], ref["queries"], ref["n_history"])
        if (d + shift, len(chunk), int(positive.sum()), a) != expected_counts:
            raise ValueError(f"{name}: test counts differ in block {d + shift}")
        pool = candidates(items[a:b][positive], counts, rng)
        if hashlib.sha256(pool).hexdigest() != ref["pool_sha256"]:
            raise ValueError(f"{name}: candidate pool differs in block {d + shift}")
        table = np.column_stack((static, item_history))
        if not np.array_equal(table[items[a:b]], chunk[:, item_cols]):
            raise ValueError(f"{name}: observed item features differ from the catalog")
        if not np.array_equal(table[pool[:, 0]], chunk[positive][:, item_cols]):
            raise ValueError(f"{name}: candidate substitution changed the positive item")
        tests.append((ref, chunk, pool, table))
    return meta, train, valid, tests
