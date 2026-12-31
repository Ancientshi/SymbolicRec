"""Training adapter for the pinned FuxiCTR 1.1.0 baseline models."""
from functools import lru_cache
from hashlib import sha256
import os
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import torch


BATCH_SIZE = 4096
WHEEL = Path(__file__).resolve().parents[2] / ".wheels" / "fuxictr-1.1.0-py3-none-any.whl"
WHEEL_SHA256 = "65f18950ddd4e6b42bdc794ce8a92b5d5c2ea01bf8c1a0c17d6af5318481f682"


def log_loss(y, p, eps=1e-7):
    """Binary log loss with the clipping threshold used by FuxiCTR 1.1.0."""
    p = np.clip(np.asarray(p, dtype=np.float64), eps, 1 - eps)
    return float(np.mean(np.where(np.asarray(y) == 1, -np.log(p), -np.log1p(-p))))


@lru_cache(maxsize=1)
def _backend():
    wheel = Path(os.environ.get("FUXICTR_WHEEL", WHEEL)).expanduser().resolve()
    if not wheel.is_file():
        raise FileNotFoundError(f"Download the FuxiCTR 1.1.0 wheel to {wheel} or set FUXICTR_WHEEL.")
    if sha256(wheel.read_bytes()).hexdigest() != WHEEL_SHA256:
        raise ValueError(f"Unexpected FuxiCTR wheel checksum: {wheel}")
    sys.path.insert(0, str(wheel))
    import fuxictr
    if fuxictr.__version__ != "1.1.0" or wheel not in Path(fuxictr.__file__).parents:
        raise ImportError("FuxiCTR was already imported from another location. Start a fresh process.")
    from fuxictr import metrics
    from fuxictr.pytorch import models
    from fuxictr.pytorch.torch_utils import seed_everything

    # NumPy 2 removed Inf and recent scikit-learn versions removed the eps argument.
    if not hasattr(np, "Inf"):
        np.Inf = np.inf
    metrics.log_loss = log_loss
    return {"DeepFM": models.DeepFM, "DCNV2": models.DCNv2}, seed_everything


class _Batches:
    def __init__(self, rows, device, shuffle, frappe):
        self.rows = torch.as_tensor(rows, device=device)
        self.shuffle = shuffle
        self.frappe = frappe

    def __len__(self):
        return (len(self.rows) + BATCH_SIZE - 1) // BATCH_SIZE

    def __iter__(self):
        rows = self.rows
        if self.shuffle:
            # The Frappe runs draw permutations on CPU even when the model is on CUDA.
            device = "cpu" if self.frappe else rows.device
            order = torch.randperm(len(rows), device=device)
            rows = rows.index_select(0, order.to(rows.device))
        for batch in rows.split(BATCH_SIZE):
            yield batch[:, :-1], batch[:, -1].float()


def _config(model, frappe, trial):
    if frappe:
        units, depth = [400, 400, 400], 4
        rate, penalty, norm = 0.001, 0.05, True
        dropout = 0.2 if model == "DeepFM" else 0.4
    elif trial == 0:
        units, depth = [128, 64], 2
        rate, penalty, norm, dropout = 0.002, 1e-6, False, 0.1
    else:
        units, depth = [256, 128, 64], 3
        rate, penalty, norm, dropout = 0.001, 1e-5, True, 0.25
    cfg = dict(learning_rate=rate, embedding_regularizer=penalty, net_regularizer=0,
               embedding_dim=10, batch_norm=norm, net_dropout=dropout)
    if model == "DeepFM":
        cfg.update(hidden_units=units, hidden_activations="relu")
    else:
        cfg.update(model_structure="parallel", use_low_rank_mixture=False, num_cross_layers=depth,
                   parallel_dnn_hidden_units=units, dnn_activations="relu")
    return cfg


def fit(model, meta, train, valid, mode, trial, seed, epochs, device, weight_root):
    """Return the validation-AUC checkpoint in evaluation mode and its validation AUC."""
    classes, seed_everything = _backend()
    if model not in classes or mode not in ("id", "full") or trial not in (0, 1) or epochs < 1:
        raise ValueError("Invalid model, input mode, trial or epoch count")
    name = meta["dataset"]
    frappe = name == "Frappe"
    spec = meta["spec"]
    if mode == "id":
        keys = ("user", "item") if frappe else ("user_id", "item_id")
        spec = {key: spec[key] for key in keys}
        train, valid = train[:, [0, 1, -1]], valid[:, [0, 1, -1]]
    fields = SimpleNamespace(feature_specs=spec, num_fields=len(spec), dataset_id=name)
    training = _Batches(train, device, True, frappe)
    validation = _Batches(valid, device, False, frappe)
    (weight_root / name).mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("highest")
    seed_everything(seed)
    net = classes[model](
        fields, gpu=(device.index or 0) if device.type == "cuda" else -1,
        model_id=f"{name}_{mode}_{model}_{seed}_{trial}", model_root=str(weight_root),
        optimizer="adam", loss="binary_crossentropy", metrics=["AUC", "logloss"],
        monitor="AUC", monitor_mode="max", patience=2, save_best_only=True, verbose=0,
        **_config(model, frappe, trial),
    )
    if not frappe:
        # The temporal protocol fixes unknown and sequence-padding embeddings at zero.
        with torch.no_grad():
            for layer in net.modules():
                if isinstance(layer, torch.nn.Embedding):
                    layer.weight[0].zero_()
                    if layer.padding_idx is not None:
                        layer.weight[layer.padding_idx].zero_()
    net.fit_generator(training, epochs=epochs, validation_data=validation, verbose=0)
    net.load_state_dict(torch.load(net.checkpoint, map_location="cpu", weights_only=True))
    net.eval()
    auc = float(net.evaluate_generator(validation)["AUC"])
    if not np.isclose(auc, net._best_metric, rtol=0, atol=1e-9):
        raise RuntimeError("Reloaded checkpoint does not reproduce its validation AUC")
    return net, auc
