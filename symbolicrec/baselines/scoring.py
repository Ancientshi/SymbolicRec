"""Evaluate observed interactions and the same sampled items as SymbolicRec."""

import numpy as np
import torch

from ..evaluation import auc, ndcg10
from .backend import BATCH_SIZE, log_loss


def _predict(net, rows, batch_size):
    def predict(batch):
        labels = torch.zeros(len(batch), device=batch.device)
        return net((batch, labels))["y_pred"].flatten()

    return torch.cat([predict(batch) for batch in rows.split(batch_size)])


@torch.inference_mode()
def score(net, meta, tests, mode, device):
    frappe = meta["dataset"] == "Frappe"
    columns = meta["item_cols"] if mode == "full" else [1]
    net.eval()
    blocks = []
    for ref, rows, pool, catalog in tests:
        x = torch.as_tensor(rows[:, :-1] if mode == "full" else rows[:, :2], device=device)
        y = rows[:, -1]
        p = _predict(net, x, BATCH_SIZE if frappe else 32768).cpu().numpy().astype(np.float64)

        # Keep user and request context fixed for the positive and all 99 alternatives.
        items = torch.as_tensor(catalog[:, :len(columns)], dtype=x.dtype, device=device)
        positives = x[torch.as_tensor(y == 1, device=device)]
        ids = torch.as_tensor(pool, dtype=torch.long, device=device)
        if not torch.equal(positives[:, columns], items[ids[:, 0]]):
            raise ValueError("The first candidate must match the observed item")
        parts = []
        size = 1024 if frappe else 512
        width = pool.shape[1]
        for queries, batch in zip(positives.split(size), ids.split(size)):
            rows = queries.repeat_interleave(width, dim=0)
            rows[:, columns] = items.index_select(0, batch.flatten())
            pred = _predict(net, rows, BATCH_SIZE if frappe else len(rows))
            parts.append(pred.reshape(-1, width))
        ranked = torch.cat(parts).cpu().numpy()
        if not np.isfinite(p).all() or not np.isfinite(ranked).all():
            raise ValueError("Nonfinite model predictions")
        if np.max(np.abs(ranked[:, 0] - p[y == 1])) >= 1e-4:
            raise ValueError("Positive predictions disagree between scoring and ranking")
        blocks.append(dict(**ref, auc=auc(y, p), logloss=log_loss(y, p), ndcg10=ndcg10(ranked)))
    return blocks
