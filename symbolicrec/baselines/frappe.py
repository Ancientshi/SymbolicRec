"""Prepare Frappe_x1 for FuxiCTR using the fixed train, validation and test splits."""
from hashlib import sha256

import numpy as np

from ..evaluation import candidates
from ..inputs import checked_file, frappe


FIELDS = "user item daytime weekday isweekend homework cost weather country city".split()


def _read(root, split):
    path = checked_file(root, f"frappe.{split}.libfm")
    raw = path.read_bytes().replace(b":1", b"")
    data = np.fromstring(raw, dtype=np.int64, sep=" ").reshape(-1, 11)
    return np.column_stack((data[:, 1:], data[:, 0] == 1))


def prepare(root, refs):
    """Return tokenized rows and a catalog indexed by the original app IDs."""
    ref, = refs
    train, valid, test = (_read(root, k) for k in ("train", "validation", "test"))
    _, items, labels, _, bounds, _, _ = frappe(root)
    n = int(bounds[1])
    positive = labels[n:] == 1
    counts = (1, len(test), int(positive.sum()), n)
    if counts != tuple(ref[k] for k in ("block", "n", "queries", "n_history")):
        raise ValueError("Frappe test split differs from the reference")
    pool = candidates(items[n:][positive], np.bincount(items[:n]), np.random.default_rng(42))
    if sha256(pool).hexdigest() != ref["pool_sha256"]:
        raise ValueError("Frappe candidate pool differs from the reference")

    spec = {}
    for j, key in enumerate(FIELDS):
        # FuxiCTR 1.1.0 orders tokens by descending count, then ascending ID.
        freq = np.bincount(train[:, j])
        seen = np.flatnonzero(freq)
        order = seen[np.argsort(-freq[seen], kind="stable")]
        lookup = np.zeros(1 + max(split[:, j].max() for split in (train, valid, test)),
                          dtype=np.int64)
        lookup[order] = np.arange(1, len(order) + 1)  # 0 denotes an unseen token.
        for split in (train, valid, test):
            split[:, j] = lookup[split[:, j]]
        spec[key] = dict(index=j, type="categorical", vocab_size=len(order) + 1)

    catalog = np.zeros((items.max() + 1, 1), dtype=np.int64)
    catalog[items[:n], 0] = train[:, 1]
    if not np.array_equal(catalog[pool[:, 0], 0], test[test[:, -1] == 1, 1]):
        raise ValueError("Frappe candidate and test item encodings disagree")
    meta = dict(dataset="Frappe", spec=spec, item_cols=[1])
    return meta, train, valid, [(ref, test, pool, catalog)]
