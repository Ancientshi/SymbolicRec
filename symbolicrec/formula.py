"""Frozen shared formula. All counts must come from history available at scoring time."""

import json
from pathlib import Path

import numpy as np
from scipy.special import expit, logit

PARAMS = json.loads(Path(__file__).with_name("formula.json").read_text())
WEIGHTS = np.array([PARAMS[k] for k in ("intercept", "user", "item")])


def baseline(q, odds=False):
    return np.log(q / (1.0 - q)) if odds else logit(q)


def lift(q, n, h, odds=False):
    """Smoothed log-odds relative to the global rate, with zero for an unseen ID."""
    lam, limit = PARAMS["smoothing"], PARAMS["clip"]
    if odds:
        value = np.log((h + lam * q) / (n - h + lam * (1.0 - q)))
    else:
        value = logit((h + lam * q) / (n + lam))
    return np.where(n == 0, 0.0, np.clip(value - baseline(q, odds), -limit, limit) / limit)


def score(q, user_lift, item_lift, *, click_log=False, odds=False):
    """Compute logits. Keep the original operation order for reproducible tie handling."""
    g = baseline(q, odds)
    if click_log:
        features = np.column_stack([np.ones_like(user_lift), user_lift, item_lift])
        return g + features @ WEIGHTS
    c, a, b = WEIGHTS
    return (g + c + b * item_lift) + a * user_lift


def predict(total_n, total_h, user_n, user_h, item_n, item_h):
    """Predict a probability from (observations, positives) for global, user and item history."""
    q = (total_h + 0.5) / (total_n + 1.0)
    return expit(score(q, lift(q, user_n, user_h), lift(q, item_n, item_h)))
