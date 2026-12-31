"""Load each target from its published files, preserving row order within ties."""

import hashlib
import json
import re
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
    "frappe.validation.libfm": "fdf4be563a7dd9b15f7a6e8b32671e90e6e7a2a2bd3af4e10bf13c5ad7e76e9e",
    "frappe.test.libfm": "a2ebaef3a9af8e55f8bb0d08bc4923965e42e43760ebd7635ac2f8c5db99e097",
}


def checked_file(root, name):
    path = root / name
    if hashlib.sha256(path.read_bytes()).hexdigest() != FILE_SHA256[name]:
        raise ValueError(f"Unexpected file version: {path}")
    return path


AGES = (1, 18, 25, 35, 45, 50, 56)
GENRES = ("Action", "Adventure", "Animation", "Children's", "Comedy", "Crime",
          "Documentary", "Drama", "Fantasy", "Film-Noir", "Horror", "Musical",
          "Mystery", "Romance", "Sci-Fi", "Thriller", "War", "Western")


def _events(raw):
    # All rows with the same timestamp belong to one block.
    x = np.fromstring(raw.replace(b"::", b" "), sep=" ", dtype=np.int64).reshape(-1, 4)
    x = x[x[:, 2] != 3]
    x = x[np.argsort(x[:, 3], kind="stable")]
    times = x[:, 3]
    cuts = np.searchsorted(times, times[np.arange(1, 15) * len(x) // 15])
    # Withdraw the 5% probe only after fixing all boundaries, including ties.
    end = cuts[9]
    keep = np.ones(len(x), dtype=bool)
    keep[np.random.default_rng(42).permutation(end)[:end // 20]] = False
    bounds = np.r_[0, np.cumsum(keep)[cuts - 1], keep.sum()]
    u, i, stars, t = x[keep].T.copy()
    assert len(bounds) == 16 and np.all(np.diff(bounds) > 0)
    edges = bounds[1:-1]
    assert (t[edges - 1] < t[edges]).all()
    context = {
        "hour": (t // 3600 % 24).astype(np.int32),
        "weekday": ((t // 86400 + 3) % 7).astype(np.int32),
        "month": (t.astype("datetime64[s]").astype("datetime64[M]").astype(np.int32) % 12 + 1),
    }
    return u, i, (stars >= 4).astype(np.int8), bounds, context


def _users(rows, large):
    fields = {name: np.zeros(len(rows) + 1, dtype=np.int32)
              for name in ("gender", "age_group", "occupation", "zip3")}
    jobs = sorted({r[3] for r in rows}) if not large else None
    for uid, a, b, job, postal in rows:
        gender, age = (a, b) if large else (b, a)
        uid = int(uid)
        fields["gender"][uid] = ("F", "M").index(gender) + 1
        fields["age_group"][uid] = np.searchsorted(AGES, int(age), side="right")
        fields["occupation"][uid] = int(job) + 1 if large else jobs.index(job) + 1
        # Base 36 also handles alphanumeric prefixes in the 100K release.
        fields["zip3"][uid] = int(postal[:3], 36) + 1
    return fields


def _movies(rows, large):
    names = GENRES if large else ("unknown", *GENRES)
    year = np.zeros(1 + max(int(r[0]) for r in rows), dtype=np.int32)
    flags = np.zeros((len(names), len(year)), dtype=np.int8)
    for row in rows:
        mid = int(row[0])
        if large:
            year[mid] = int(re.search(r"\((\d{4})\)\s*$", row[1]).group(1))
            for tag in row[2].split("|"):
                flags[names.index(tag), mid] = 1
        else:
            # Missing release date remains 0, a separate category.
            if row[2]:
                year[mid] = int(row[2][-4:])
            flags[:, mid] = row[5:]
        assert flags[:, mid].sum() > 0
    fields = {"release_year": year}
    for tag, indicator in zip(names, flags):
        fields["genre_" + tag.lower().replace("'", "").replace("-", "_")] = indicator
    return fields


def movielens(name, root, with_fields=False):
    large = name == "1M"
    stem = "ml-1m" if large else "ml-100k"
    path = checked_file(root, stem + ".zip")
    with ZipFile(path) as archive:
        def rows(file):
            lines = archive.read(f"{stem}/{file}").decode("latin1").splitlines()
            return [line.split("::" if large else "|") for line in lines]

        if with_fields:
            users = _users(rows("users.dat" if large else "u.user"), large)
            movies = _movies(rows("movies.dat" if large else "u.item"), large)
        ratings = archive.read(f"{stem}/" + ("ratings.dat" if large else "u.data"))
    u, i, y, bounds, context = _events(ratings)
    if not with_fields:
        # Zero-shot scoring only needs the combined history and the five test blocks.
        return u, i, y, None, np.r_[0, bounds[10:]], 1, 10
    return u, i, y, None, bounds, 10, 1, users, movies, context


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


def load(name, root, with_fields=False):
    """Return user, item, label, feedback availability, bounds, first test index, ID shift."""
    if name in MOVIES:
        return movielens(name, root, with_fields)
    if name == "Frappe":
        return frappe(root)

    from .ctr import load_ctr

    stream = load_ctr(name, root, with_fields=with_fields)
    expected = json.loads(Path(__file__).with_name("ctr_checksums.json").read_text())[name]
    for key, values in zip(("u", "i", "y", "ready"), stream[:4]):
        if values is not None:
            raw = np.ascontiguousarray(values, dtype="<i4")
            if hashlib.sha256(raw).hexdigest() != expected[key]:
                raise ValueError(f"{name}: unexpected column {key}. Check input version and order.")
    return stream
