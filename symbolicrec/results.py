"""Check the published tables without raw data, or compare them with a fresh run."""

import csv
import math
from collections import defaultdict
from pathlib import Path
from statistics import mean, stdev

RESULTS = Path(__file__).resolve().parents[1] / "results"
METRICS = ("auc", "logloss", "ndcg10")
SEEDS = (17, 29, 43, 71, 101)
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


def _verify_baselines(blocks, summary):
    """Rebuild the comparison table from the individual supervised runs."""
    scored = read(RESULTS / "baseline_blocks.csv")
    runs = read(RESULTS / "baseline_seeds.csv")
    comparison = read(RESULTS / "comparison.csv")
    groups = defaultdict(list)
    for row in scored:
        groups[row["dataset"], row["model"], row["mode"], int(row["seed"])].append(row)

    counts = ("block", "n", "queries", "n_history", "pool_sha256")
    expected_runs, expected_table = [], []
    for base in summary:
        name = base["dataset"]
        refs = [{k: r[k] for k in counts} for r in blocks if r["dataset"] == name]
        table = {m: dict(dataset=name, metric=m, SymbolicRec=float(base[m])) for m in METRICS}
        for model in ("DeepFM", "DCNV2"):
            for mode in ("full", "id"):
                group = []
                for seed in SEEDS:
                    key = (name, model, mode, seed)
                    rows = groups.pop(key, [])
                    if [{k: r[k] for k in counts} for r in rows] != refs:
                        raise ValueError(f"Test blocks or candidate pools differ for {key}")
                    run = summarize(name, rows)
                    run.update(model=model, mode=mode, seed=seed)
                    group.append(run)
                expected_runs.extend(group)
                column = f"{model}_{mode}"
                for metric in METRICS:
                    values = [run[metric] for run in group]
                    table[metric][column] = mean(values)
                    table[metric][column + "_sd"] = stdev(values)
        expected_table.extend(table.values())
    if groups:
        raise ValueError("Unexpected extra supervised runs")
    check(runs, expected_runs)
    if len(comparison) != len(expected_table):
        raise ValueError("Incorrect comparison table length")
    for got, ref in zip(comparison, expected_table):
        for k, v in ref.items():
            if isinstance(v, str):
                ok = got[k] == v
            else:
                ok = math.isclose(float(got[k]), v, rel_tol=0, abs_tol=1e-12)
            if not ok:
                raise ValueError(f"Mismatch in {ref['dataset']} {ref['metric']} {k}")
    print(f"Verified {len(scored)} supervised blocks, {len(runs)} runs and {len(comparison)} comparison rows.")


def verify(run=None):
    blocks = read(RESULTS / "blocks.csv")
    summary = read(RESULTS / "summary.csv")
    keys = [(name, b) for name, ids in BLOCKS.items() for b in ids]
    if [(r["dataset"], int(r["block"])) for r in blocks] != keys:
        raise ValueError("Missing, reordered or duplicate reference blocks")
    check([summarize(k, [r for r in blocks if r["dataset"] == k]) for k in BLOCKS], summary)
    print(f"Verified {len(summary)} summaries from {len(blocks)} reference blocks.")
    if run is None:
        _verify_baselines(blocks, summary)
    else:
        new_summary = read(run / "summary.csv")
        names = {r["dataset"] for r in new_summary}
        if not names or not names.issubset(BLOCKS):
            raise ValueError("Empty or invalid dataset selection")
        check(new_summary, [r for r in summary if r["dataset"] in names])
        new_blocks = read(run / "blocks.csv")
        check(new_blocks, [r for r in blocks if r["dataset"] in names])
        print(f"Matched all metrics, counts and candidate hashes for {len(new_blocks)} blocks.")


def write_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
