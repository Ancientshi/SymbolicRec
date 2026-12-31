"""Nine features computed from the feedback visible before each block."""

import numpy as np
from scipy.special import logit


NAMES = (
    "user_lift", "item_lift", "daypart_lift",
    "user_frequency", "item_frequency", "daypart_frequency",
    "user_change", "item_change", "item_recent_fraction",
)
ITEM_COLUMNS = (1, 4, 7, 8)


def block(users, items, dayparts, labels, ready, bounds, d, n_items):
    """Return observed features, item features and historical exposure counts.

    Use raw IDs so users and items can accumulate history even if they were
    absent from the training vocabulary. A daypart spans six hours.
    """
    prev, start, stop = bounds[d - 1:d + 2]
    arrived = labels[:start] == 1 if ready is None else ready[:start] <= d
    q = (arrived.sum() + 0.5) / (start + 1.0)
    offset = logit(q) if ready is not None else np.log(q / (1.0 - q))

    def lift(n, h):
        # Preserve the log-odds evaluation order used in each benchmark.
        if ready is not None:
            return logit((h + 50 * q) / (n + 50)) - offset
        return np.log((h + 50 * q) / (n - h + 50 * (1.0 - q))) - offset

    rows = np.empty((stop - start, len(NAMES)), dtype=np.float32)
    for j, keys in enumerate((users, items, dayparts)):
        past = keys[:start]
        ids = keys[start:stop]
        size = n_items if j == 1 else int(ids.max()) + 1
        n = np.bincount(past, minlength=size)
        h = np.bincount(past[arrived], minlength=len(n))
        raw = lift(n, h)
        value = np.where(n == 0, 0.0, np.clip(raw, -3, 3) / 3)
        frequency = np.minimum(1.0, np.log1p(n) / 14.0)
        rows[:, j] = value[ids]
        rows[:, j + 3] = frequency[ids]
        if j == 2:
            continue

        # Compare the previous block with the complete prefix, using the same q.
        m = np.bincount(past[prev:], minlength=len(n))
        r = np.bincount(past[prev:][arrived[prev:]], minlength=len(n))
        change = np.clip(lift(m, r) - raw, -3, 3) / 3
        change[np.abs(change) < 1e-14] = 0.0
        rows[:, j + 6] = change[ids]
        if j == 1:
            fraction = m / (1.0 + n)
            rows[:, 8] = fraction[ids]
            catalog = np.column_stack((value, frequency, change, fraction)).astype(np.float32)
            counts = n
    return rows, catalog, counts
