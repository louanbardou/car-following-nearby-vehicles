"""Decoy neighbor slots: vehicles that should not influence the ego driver.

decoy_hard1  nearest vehicle ahead, 2 or 3 lanes away, same time
decoy_hard2  nearest vehicle behind, 2 or 3 lanes away, same time
decoy_hard3  nearest vehicle more than FAR m behind, same or adjacent lane, same time
decoy_easy   the second leader of another track recorded at another time
"""
import numpy as np
import pandas as pd

from wiw.common import MAX_RANGE

HARD = ("decoy_hard1", "decoy_hard2", "decoy_hard3")
EASY = "decoy_easy"
DECOYS = (EASY,) + HARD
DONOR = "lead2"     # slot borrowed for the easy decoy
FAR = 100.0         # m


def add_hard(df: pd.DataFrame) -> pd.DataFrame:
    """Add the id, s, v and dv columns of the hard decoys (before computing delays)."""
    n = len(df)
    frame = df.groupby(["site", "period", "t"], sort=True).ngroup().to_numpy()
    lane = df["lane"].to_numpy().astype(np.int64)
    x = df["x"].to_numpy(float)
    v = df["v"].to_numpy(float)
    length = df["length"].to_numpy(float)
    track = df["track"].to_numpy()

    # one sortable key per (frame, lane)
    width = int(lane.max()) + 8
    group = frame * width + lane + 3
    offset = x - x.min()
    span = offset.max() + 1.0
    key = group * span + offset
    order = np.argsort(key, kind="stable")
    key, sorted_group = key[order], group[order]

    def search(step, shift, ahead):
        """Row of the first vehicle ahead of (or behind) x + shift, `step` lanes over."""
        target = group + step
        wanted = target * span + offset + shift
        if ahead:
            i = np.searchsorted(key, wanted, side="right")
        else:
            i = np.searchsorted(key, wanted, side="left") - 1
        ok = (i >= 0) & (i < n)
        i = np.where(ok, i, 0)
        ok &= sorted_group[i] == target
        return np.where(ok, order[i], -1)

    def nearest(candidates, reach):
        j = np.stack(candidates)
        distance = np.where(j >= 0, np.abs(x[j] - x), np.inf)
        best = np.argmin(distance, axis=0)
        column = np.arange(n)
        return np.where(distance[best, column] <= reach, j[best, column], -1)

    steps = (-3, -2, 2, 3)
    found = {
        "decoy_hard1": (nearest([search(d, 0.0, True) for d in steps], MAX_RANGE), False),
        "decoy_hard2": (nearest([search(d, 0.0, False) for d in steps], MAX_RANGE), True),
        "decoy_hard3": (nearest([search(d, -FAR, False) for d in (-1, 0, 1)], FAR + MAX_RANGE), True),
    }
    columns = {}
    for slot, (j, behind) in found.items():
        ok = j >= 0
        gap = (x - length - x[j]) if behind else (x[j] - length[j] - x)
        columns[f"{slot}_id"] = np.where(ok, track[j], -1)
        columns[f"{slot}_s"] = np.where(ok, gap, np.nan)
        columns[f"{slot}_v"] = np.where(ok, v[j], np.nan)
        columns[f"{slot}_dv"] = np.where(ok, v[j] - v, np.nan)
    return pd.concat([df, pd.DataFrame(columns, index=df.index)], axis=1)


def add_easy(frame: pd.DataFrame, split: np.ndarray) -> pd.DataFrame:
    """Add the easy decoy, borrowed from another track of the same split.

    frame must be sorted by (track, t).
    """
    track = frame["track"].to_numpy()
    t = frame["t"].to_numpy()
    donor_row = np.zeros(len(frame), int)
    for name in pd.unique(split):
        rows = np.flatnonzero(split == name)
        _, first, count = np.unique(track[rows], return_index=True, return_counts=True)
        by_time = np.argsort(t[rows][first], kind="stable")
        m = len(by_time)
        for position, i in enumerate(by_time):
            d = by_time[(position + m // 2) % m]
            mine = rows[first[i]:first[i] + count[i]]
            # half-length shift: another time even if both tracks start together
            donor_row[mine] = rows[first[d] + (np.arange(count[i]) + count[d] // 2) % count[d]]

    s = frame[f"{DONOR}_s_lag"].to_numpy()[donor_row]
    v = frame[f"{DONOR}_v_lag"].to_numpy()[donor_row]
    ok = frame[f"{DONOR}_ok"].to_numpy()[donor_row]
    columns = {f"{EASY}_s_lag": s, f"{EASY}_v_lag": v,
               f"{EASY}_dv_lag": v - frame["v_lag"].to_numpy(), f"{EASY}_ok": ok}
    return pd.concat([frame, pd.DataFrame(columns, index=frame.index)], axis=1)
