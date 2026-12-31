"""Evaluate the frozen shared formula from local target files. No training is performed."""

import argparse
import sys
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from symbolicrec.evaluation import evaluate
from symbolicrec.inputs import TARGETS
from symbolicrec.results import RESULTS, summarize, verify, write_csv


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
            parser.error(f"{name}: missing {error.filename}. See the input table in DATA.md.")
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
