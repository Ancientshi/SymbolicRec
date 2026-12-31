"""Evaluate the frozen shared formula from local target files. No training is performed."""

import argparse
import csv
import hashlib
from pathlib import Path

import numpy as np

from formula import lift, score
from inputs import CLICK_LOGS, TARGETS, load
from verify import RESULTS, summarize, verify


def auc(y, scores):
    """Probability a positive beats a negative, counting ties as half."""
    pos = scores[y == 1]
    neg = np.sort(scores[y == 0])
    if not len(pos) or not len(neg):
        raise ValueError("AUC requires both classes")
    left = np.searchsorted(neg, pos, side="left")
    right = np.searchsorted(neg, pos, side="right")
    return float((left.sum() + right.sum()) / (2 * len(pos) * len(neg)))


def candidates(targets, counts, rng):
    """The positive is in column zero. Sample 99 other distinct historical items."""
    eligible = np.flatnonzero(counts)
    if len(eligible) < 100:
        raise ValueError("Insufficient catalog for this protocol")
    pool = np.empty((len(targets), 100), dtype="<i4")
    pool[:, 0] = targets
    skip = np.searchsorted(eligible, targets)
    seen = counts[targets] > 0
    for row in range(len(targets)):
        picks = rng.choice(len(eligible) - int(seen[row]), 99, replace=False)
        if seen[row]:
            picks += picks >= skip[row]
        pool[row, 1:] = eligible[picks]
    return pool


def ndcg10(scores):
    """Average the single relevant item's discount over all positions in its tie."""
    ahead = (scores > scores[:, :1]).sum(axis=1)
    tied = (scores == scores[:, :1]).sum(axis=1)
    discounts = np.zeros(scores.shape[1])
    discounts[:10] = 1 / np.log2(2 + np.arange(10))
    cumulative = np.r_[0.0, np.cumsum(discounts)]
    return float(((cumulative[ahead + tied] - cumulative[ahead]) / tied).mean())


def evaluate(name, data_dir):
    users, items, labels, ready, bounds, first, shift = load(name, data_dir)
    rng = np.random.default_rng(42)
    # Equivalent log-odds expressions, evaluated as in each original benchmark.
    odds = name in ("MIND", "Taobao")
    for d in range(first, len(bounds) - 1):
        a, b = bounds[d:d + 2]
        known = labels[:a] == 1 if ready is None else ready[:a] <= d
        q = (known.sum() + 0.5) / (a + 1.0)

        def history(ids):
            past = ids[:a]
            size = int(ids[:b].max()) + 1
            n = np.bincount(past, minlength=size)
            h = np.bincount(past[known], minlength=size)
            return n, lift(q, n, h, odds)

        _, user = history(users)
        counts, item = history(items)
        u, i, y = users[a:b], items[a:b], labels[a:b]
        z = score(q, user[u], item[i], click_log=name in CLICK_LOGS, odds=odds)
        pool = candidates(i[y == 1], counts, rng)
        # User and baseline are constant within each query. The item weight is positive.
        yield dict(dataset=name, block=d + shift, n=len(y), queries=len(pool), n_history=int(a),
                   auc=auc(y, z), logloss=float(np.logaddexp(0.0, (1.0 - 2.0 * y) * z).mean()),
                   ndcg10=ndcg10(item[pool]), pool_sha256=hashlib.sha256(pool).hexdigest())


def write_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data"), help="Directory of raw files")
    parser.add_argument("--datasets", nargs="+", choices=TARGETS, default=TARGETS)
    parser.add_argument("--out", type=Path, default=Path("runs"), help="Output directory")
    parser.add_argument("--check", action="store_true", help="Compare with archived results")
    args = parser.parse_args()
    if args.out.resolve() == RESULTS:
        parser.error("Choose an output directory separate from the reference results")
    blocks, summary = [], []
    print("Dataset      Blocks        AUC     LogLoss    NDCG@10", flush=True)
    for name in TARGETS:
        if name not in args.datasets:
            continue
        try:
            rows = list(evaluate(name, args.data))
        except FileNotFoundError as error:
            parser.error(f"{name}: missing {error.filename}. See the input table in README.md.")
        blocks.extend(rows)
        result = summarize(name, rows)
        summary.append(result)
        print("{dataset:12} {blocks:6} {auc:10.6f} {logloss:11.6f} {ndcg10:10.6f}".format(**result),
              flush=True)
    args.out.mkdir(parents=True, exist_ok=True)
    write_csv(args.out / "blocks.csv", blocks)
    write_csv(args.out / "summary.csv", summary)
    if args.check:
        verify(args.out)


if __name__ == "__main__":
    main()
