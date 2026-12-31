"""Check the published tables without raw data, or compare them with a fresh run."""

import argparse
import csv
import math
from pathlib import Path

RESULTS = Path(__file__).resolve().parent / "results"
METRICS = ("auc", "logloss", "ndcg10")
BLOCKS = {
    "ZhihuRec": range(28, 40), "MIND": range(22, 32), "Taobao": range(22, 32),
    "1M": range(11, 16), "100K": range(11, 16), "Frappe": range(1, 2),
}


def read(path):
    with path.open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def summarize(name, rows):
    summary = dict(dataset=name, blocks=len(rows))
    for key in ("n", "queries"):
        summary[key] = sum(int(r[key]) for r in rows)
    for key in METRICS:
        summary[key] = math.fsum(float(r[key]) for r in rows) / len(rows)
    return summary


def check(actual, expected):
    """Compare counts, IDs and candidate hashes exactly. Allow for floating point rounding."""
    if len(actual) != len(expected):
        raise ValueError(f"Expected {len(expected)} rows, got {len(actual)}")
    for got, ref in zip(actual, expected):
        for key, value in ref.items():
            if key in METRICS:
                ok = math.isclose(float(got[key]), float(value), rel_tol=0, abs_tol=1e-12)
            else:
                ok = str(got[key]) == str(value)
            if not ok:
                label = f"{ref['dataset']} {ref.get('block', 'summary')}"
                raise ValueError(f"{label}: {key} expected {value}, got {got[key]}")


def verify(run=None):
    blocks = read(RESULTS / "blocks.csv")
    summary = read(RESULTS / "summary.csv")
    keys = [(name, b) for name, ids in BLOCKS.items() for b in ids]
    if [(r["dataset"], int(r["block"])) for r in blocks] != keys:
        raise ValueError("Missing, reordered or duplicate reference blocks")
    check([summarize(k, [r for r in blocks if r["dataset"] == k]) for k in BLOCKS], summary)
    print(f"Verified {len(summary)} summaries from {len(blocks)} reference blocks.")
    if run is not None:
        new_summary = read(run / "summary.csv")
        names = {r["dataset"] for r in new_summary}
        if not names or not names.issubset(BLOCKS):
            raise ValueError("Empty or invalid dataset selection")
        check(new_summary, [r for r in summary if r["dataset"] in names])
        new_blocks = read(run / "blocks.csv")
        check(new_blocks, [r for r in blocks if r["dataset"] in names])
        print(f"Matched all metrics, counts and candidate hashes for {len(new_blocks)} blocks.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path, nargs="?", help="Optional run directory to compare")
    verify(parser.parse_args().run)
