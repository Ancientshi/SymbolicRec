"""Reconstruct time-ordered click streams from local copies of the three logs."""

import gzip
from io import BytesIO
from itertools import islice
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd


def _encode(values):
    """Number IDs in first-occurrence order within the sorted sample."""
    return pd.factorize(values, sort=False)[0].astype(np.int32)


def _zhihu(root):
    # Only this prefix is needed. The last row checks the user boundary.
    path = root / "inter_impression.csv.gz"
    if not path.exists():
        path = root / "inter_impression.csv"
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rb") as stream:
        raw = b"".join(islice(stream, 2_000_001))
    frame = pd.read_csv(BytesIO(raw), names=["user", "item", "time", "click"], dtype="int64")
    if len(frame) != 2_000_001:
        raise ValueError("ZhihuRec requires at least 2,000,001 impression rows")

    first = frame.iloc[:999_970]
    second = frame.iloc[999_970:2_000_000]
    keep = ~second.user.isin(first.user)
    if second.user.iloc[-1] == frame.user.iloc[2_000_000]:
        keep &= second.user != second.user.iloc[-1]
    log = second.loc[keep].sort_values("time", kind="stable")
    users = np.unique(log.user.to_numpy(), return_inverse=True)[1]
    items = _encode(log.item)
    times, clicks = log.time.to_numpy(), log.click.to_numpy()
    start = int(pd.Timestamp("2018-05-03 00:00:00+08:00").timestamp())
    step = 6 * 3600
    blocks = np.minimum(39, (times - start) // step)
    # A positive enters history only after both impression and click have occurred.
    ready = np.where(clicks > 0, (np.maximum(times, clicks) - start) // step + 1, 100)
    if np.any(ready <= blocks):
        raise ValueError("ZhihuRec feedback must follow the impression block")
    return users, items, (clicks > 0).astype(np.int8), ready, blocks


def _mind(root):
    with ZipFile(root / "MINDsmall_train.zip") as archive, archive.open("behaviors.tsv") as stream:
        frame = pd.read_csv(stream, sep="\t", names=["id", "user", "time", "history", "items"],
                            usecols=["user", "time", "items"], na_filter=False)
    frame["time"] = pd.to_datetime(frame.time, format="%m/%d/%Y %I:%M:%S %p")
    frame = frame.sort_values("time", kind="stable", ignore_index=True)
    sizes = frame["items"].str.count(r"\S+").to_numpy()
    # Preserve entire slates and drop the whole second that would exceed the cap.
    end = np.searchsorted(sizes.cumsum(), 1_500_000, side="right")
    if end < len(frame):
        end = frame.time.searchsorted(frame.time.iloc[end], side="left")
    frame = frame.iloc[:end]
    records = frame["items"].str.split().explode(ignore_index=True)
    if not records.str.fullmatch(r"N[0-9]+-[01]").all():
        raise ValueError("Expected labeled candidates in MIND-small training behaviors")
    seconds = frame.time.to_numpy().astype("datetime64[s]").astype(np.int64)
    users = np.repeat(_encode(frame.user), sizes[:end])
    items = _encode(records.str[:-2])
    labels = records.str[-1].to_numpy(dtype=np.int8)
    return users, items, labels, np.repeat(seconds, sizes[:end])


def _sample_users(users):
    """SplitMix64 modulo 20 selects all rows for about five percent of users."""
    z = np.asarray(users, dtype=np.uint64) + np.uint64(0x9E3779B97F4A7C15)
    z = (z ^ (z >> 30)) * np.uint64(0xBF58476D1CE4E5B9)
    z = (z ^ (z >> 27)) * np.uint64(0x94D049BB133111EB)
    return (z ^ (z >> 31)) % 20 == 0


def _taobao(root):
    path = root / "raw_sample.csv"
    columns = ["user", "adgroup_id", "time_stamp", "clk", "nonclk"]
    parts = []

    def collect(stream):
        for chunk in pd.read_csv(stream, usecols=columns, dtype="int64", chunksize=500_000):
            if not (chunk.clk.isin([0, 1]) & (chunk.clk + chunk.nonclk == 1)).all():
                raise ValueError("Invalid Taobao click indicators")
            parts.append(chunk.loc[_sample_users(chunk.user), columns[:-1]].copy())

    if path.exists():
        with path.open("rb") as stream:
            collect(stream)
    else:
        with ZipFile(root / "raw_sample.csv.zip") as archive, archive.open("raw_sample.csv") as stream:
            collect(stream)
    log = pd.concat(parts, ignore_index=True).sort_values("time_stamp", kind="stable")
    return (_encode(log.user), _encode(log.adgroup_id),
            log.clk.to_numpy(dtype=np.int8), log.time_stamp.to_numpy())


def load_ctr(name, data_dir):
    """Return users, items, labels, feedback availability, block bounds, first test block and shift."""
    root = Path(data_dir)
    expected = {"ZhihuRec": 999_944, "MIND": 1_499_964, "Taobao": 1_328_519}
    if name == "ZhihuRec":
        users, items, labels, ready, blocks = _zhihu(root)
        first, total = 28, 40
    elif name in ("MIND", "Taobao"):
        users, items, labels, times = (_mind if name == "MIND" else _taobao)(root)
        first, total = 22, 32
        blocks = (times - times[0]) * total // (times[-1] - times[0] + 1)
        ready = None
    else:
        raise ValueError(f"Unknown click dataset: {name}")
    bounds = np.searchsorted(blocks, np.arange(total + 1))
    if len(labels) != expected[name] or bounds[0] != 0 or bounds[-1] != len(labels) or np.any(np.diff(bounds) <= 0):
        raise ValueError(f"Unexpected sample size or time boundaries for {name}")
    return users.astype(np.int64, copy=False), items, labels, ready, bounds, first, 0
