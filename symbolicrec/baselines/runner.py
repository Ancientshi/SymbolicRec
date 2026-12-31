"""Run the supervised FuxiCTR baselines on the published test blocks."""

import argparse
from pathlib import Path
from statistics import mean, stdev

from ..inputs import TARGETS
from ..results import METRICS, RESULTS, SEEDS, read, summarize, write_csv


def prepare(name, root):
    from . import frappe, temporal

    refs = []
    for row in read(RESULTS / "blocks.csv"):
        if row["dataset"] == name:
            ref = {k: int(row[k]) for k in ("block", "n", "queries", "n_history")}
            refs.append(dict(**ref, pool_sha256=row["pool_sha256"]))
    if name == "Frappe":
        return frappe.prepare(root, refs)
    return temporal.prepare(name, root, refs)


def run_setting(model, mode, data, args, device):
    from .backend import fit
    from .scoring import score

    meta, train, valid, tests = data
    name = meta["dataset"]
    frappe = name == "Frappe"
    epochs = args.epochs or (100 if frappe else 40)
    key = dict(dataset=name, model=model, mode=mode)
    runs, blocks = [], []
    selected = 0
    for seed in args.seeds:
        # Choose the configuration once on validation AUC, separately for each input mode.
        trials = (0, 1) if seed == 17 and not frappe else (selected,)
        best_auc = -1.0
        for trial in trials:
            net, val_auc = fit(model, meta, train, valid, mode, trial, seed, epochs,
                               device, args.out / "weights")
            if val_auc > best_auc:
                best, best_auc, selected = net, val_auc, trial
            del net
        metrics = score(best, meta, tests, mode, device)
        del best
        blocks.extend(dict(**key, seed=seed, **r) for r in metrics)
        run = summarize(name, metrics)
        run.update(model=model, mode=mode, seed=seed, trial=selected, validation_auc=best_auc)
        runs.append(run)
        print(f"{name} {model} {mode} seed={seed} AUC={run['auc']:.6f} "
              f"LogLoss={run['logloss']:.6f} NDCG@10={run['ndcg10']:.6f}", flush=True)

    summary = dict(**key, seeds=len(runs))
    for metric in METRICS:
        values = [r[metric] for r in runs]
        summary[metric] = mean(values)
        summary[metric + "_sd"] = stdev(values) if len(values) > 1 else ""
    return blocks, runs, summary


def main(model):
    parser = argparse.ArgumentParser(description=f"Run {model} using FuxiCTR 1.1.0")
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--datasets", nargs="+", choices=TARGETS, default=TARGETS)
    parser.add_argument("--modes", nargs="+", choices=("full", "id"), default=("full", "id"))
    parser.add_argument("--seeds", nargs="+", type=int, default=SEEDS,
                        help="Start with 17 for validation selection")
    parser.add_argument("--epochs", type=int, help="Override maximum epochs for a short test")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--out", type=Path, default=Path("runs") / model.lower())
    args = parser.parse_args()
    if args.out.resolve() == RESULTS:
        parser.error("Choose a directory separate from the published results")
    if args.seeds[0] != 17 or len(set(args.seeds)) != len(args.seeds):
        parser.error("Use distinct seeds starting with 17")
    if args.epochs is not None and args.epochs < 1:
        parser.error("Use at least one epoch")

    import torch

    device = args.device
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is unavailable. Use --device cpu or install PyTorch with CUDA.")
    args.out.mkdir(parents=True, exist_ok=True)
    blocks, runs, summaries = [], [], []
    try:
        for name in dict.fromkeys(args.datasets):
            print(f"Preparing {name} on {device}", flush=True)
            data = prepare(name, args.data)
            for mode in dict.fromkeys(args.modes):
                rows, seeds, result = run_setting(model, mode, data, args, torch.device(device))
                blocks.extend(rows)
                runs.extend(seeds)
                summaries.append(result)
                write_csv(args.out / "blocks.csv", blocks)
                write_csv(args.out / "seeds.csv", runs)
                write_csv(args.out / "summary.csv", summaries)
            del data
    except FileNotFoundError as error:
        parser.error(f"{error} See DATA.md for dependencies and required files.")
