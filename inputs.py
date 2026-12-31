"""Load each target from its published files, preserving row order within ties."""

import hashlib
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np

CLICK_LOGS = ("ZhihuRec", "MIND", "Taobao")
MOVIES = ("1M", "100K")
TARGETS = CLICK_LOGS + MOVIES + ("Frappe",)
FILE_SHA256 = {
    "ml-1m.zip": "a6898adb50b9ca05aa231689da44c217cb524e7ebd39d264c56e2832f2c54e20",
    "ml-100k.zip": "50d2a982c66986937beb9ffb3aa76efe955bf3d5c6b761f4e3a7cd717c6a3229",
    "frappe.train.libfm": "53c40e234c98754d8de72b2cb8136b46961452efc28be4731a2a52cc0050f6f8",
    "frappe.test.libfm": "a2ebaef3a9af8e55f8bb0d08bc4923965e42e43760ebd7635ac2f8c5db99e097",
}


def checked_file(root, name):
    path = root / name
    if hashlib.sha256(path.read_bytes()).hexdigest() != FILE_SHA256[name]:
        raise ValueError(f"Unexpected file version: {path}")
    return path


def movielens(name, root):
    large = name == "1M"
    filename = "ml-1m.zip" if large else "ml-100k.zip"
    with ZipFile(checked_file(root, filename)) as archive:
        data = archive.read("ml-1m/ratings.dat" if large else "ml-100k/u.data")
    if large:
        data = data.replace(b"::", b" ")
    ratings = np.fromstring(data, dtype=np.int64, sep=" ").reshape(-1, 4)
    user, item, stars, time = ratings[ratings[:, 2] != 3].T

    # Move each split back to the beginning of its timestamp.
    order = np.argsort(time, kind="stable")
    times = time[order]
    cuts = np.searchsorted(times, times[np.arange(1, 15) * len(order) // 15])
    blocks = np.split(order, cuts)
    history = np.concatenate(blocks[:10])
    # Permanently exclude the probe used by the original MovieLens protocol.
    keep = np.ones(len(history), dtype=bool)
    keep[np.random.default_rng(42).permutation(len(history))[:len(history) // 20]] = False
    parts = [history[keep], *blocks[10:]]
    rows = np.concatenate(parts)
    bounds = np.r_[0, np.cumsum([len(part) for part in parts])]
    return user[rows], item[rows], (stars[rows] >= 4).astype(np.int8), None, bounds, 1, 10


def frappe(root):
    def read(split):
        path = checked_file(root, f"frappe.{split}.libfm")
        raw = path.read_bytes().replace(b":1", b"")
        data = np.fromstring(raw, dtype=np.int32, sep=" ").reshape(-1, 11)
        # The NFM encoding assigns the first 957 indices to users.
        return data[:, 1], data[:, 2] - 957, (data[:, 0] == 1).astype(np.int8)

    train, test = read("train"), read("test")
    u, i, y = (np.concatenate(pair) for pair in zip(train, test))
    return u, i, y, None, np.array([0, len(train[0]), len(y)]), 1, 0


def load(name, root):
    """Return user, item, label, feedback availability, bounds, first test index, ID shift."""
    if name in MOVIES:
        return movielens(name, root)
    if name == "Frappe":
        return frappe(root)

    from ctr import load_ctr

    stream = load_ctr(name, root)
    expected = json.loads(Path(__file__).with_name("ctr_checksums.json").read_text())[name]
    for key, values in zip(("u", "i", "y", "ready"), stream[:4]):
        if values is not None:
            raw = np.ascontiguousarray(values, dtype="<i4")
            if hashlib.sha256(raw).hexdigest() != expected[key]:
                raise ValueError(f"{name}: unexpected column {key}. Check input version and order.")
    return stream
