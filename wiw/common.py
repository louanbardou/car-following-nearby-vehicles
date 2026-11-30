"""Shared table format, neighbor search and delayed features.

One row per (vehicle, time step), 10 Hz, SI units.

Base columns
    site, period   recording site and recording period
    track          integer id, unique within a table, one continuous time segment
    t              time in ms
    lane           1 is the leftmost lane
    x              front bumper position (m), increasing downstream
    length         vehicle length (m)
    v, a           speed (m/s) and acceleration (m/s^2)
    valid          row can be used for fitting
    split          "train", "val", "test" or "external"

Neighbor columns, for each slot in SLOTS
    <slot>_id      track of the neighbor, -1 if none
    <slot>_s       bumper-to-bumper gap (m), positive away from the ego vehicle
    <slot>_v       neighbor speed (m/s)
    <slot>_dv      neighbor speed minus ego speed (m/s)
"""
import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view
from scipy.signal import savgol_coeffs, savgol_filter

DT = 0.1
SLOTS = ("lead", "lead2", "follow", "left_lead", "right_lead", "adj_rear")
BASE_COLUMNS = ("site", "period", "track", "t", "lane", "x", "length", "v", "a", "valid", "split")
MAX_RANGE = 150.0  # m

# Past of the ego and of its leader, as offsets (s) further back than tau.
EGO_OFFSETS = (0.2, 0.4, 0.6, 0.9, 1.2, 1.5, 2.0)
LEAD_OFFSETS = (0.2, 0.5, 1.0, 2.0)
HISTORY = tuple(f"h_{name}{i}" for name in ("a", "v") for i in range(len(EGO_OFFSETS))) + tuple(
    f"h_{name}{i}" for name in ("ls", "ldv") for i in range(len(LEAD_OFFSETS)))


def kinematics(x, window: float = 0.9, causal: bool = False, order: int = 3):
    """Smoothed position, speed and acceleration of one track; window in seconds."""
    x = np.asarray(x, float)
    w = int(round(window / DT)) | 1
    out = [np.full(len(x), np.nan) for _ in range(3)]
    if len(x) < w:
        return tuple(out)
    shifted = x - x[0]
    for deriv in range(3):
        if causal:
            c = savgol_coeffs(w, order, deriv=deriv, delta=DT, pos=w - 1, use="dot")
            out[deriv][w - 1:] = sliding_window_view(shifted, w) @ c
        else:
            out[deriv] = savgol_filter(shifted, w, order, deriv=deriv, delta=DT, mode="interp")
    out[0] += x[0]
    return tuple(out)


def add_neighbors(df: pd.DataFrame, max_range: float = MAX_RANGE) -> pd.DataFrame:
    """Copy of df sorted by (track, t), with the neighbor columns."""
    df = df.sort_values(["site", "period", "t", "lane", "x"], kind="stable").reset_index(drop=True)
    n = len(df)
    frame = df.groupby(["site", "period", "t"], sort=True).ngroup().to_numpy()
    lane = df["lane"].to_numpy().astype(np.int64)
    x = df["x"].to_numpy(float)
    if not np.isfinite(x).all():
        raise ValueError("x must be finite")
    v = df["v"].to_numpy(float)
    length = df["length"].to_numpy(float)
    track = df["track"].to_numpy()

    # One sortable key per (frame, lane); x is shifted into [0, span).
    width = int(lane.max()) + 2
    group = frame * width + lane
    offset = x - x.min()
    span = offset.max() + 1.0
    key = group * span + offset
    index = np.arange(n)

    def pick(j, target_group):
        ok = (j >= 0) & (j < n)
        j = np.where(ok, j, 0)
        return np.where(ok & (group[j] == target_group), j, -1)

    found = {
        "lead": pick(index + 1, group),
        "lead2": pick(index + 2, group),
        "follow": pick(index - 1, group),
    }
    rear = []
    for name, step in (("left_lead", -1), ("right_lead", 1)):
        target = group + step
        ahead = np.searchsorted(key, target * span + offset, side="right")
        found[name] = pick(ahead, target)
        rear.append(pick(ahead - 1, target))
    left, right = rear
    left_gap = np.where(left >= 0, x - x[left], np.inf)
    right_gap = np.where(right >= 0, x - x[right], np.inf)
    found["adj_rear"] = np.where(left_gap <= right_gap, left, right)

    columns = {}
    for slot in SLOTS:
        j = found[slot]
        behind = slot in ("follow", "adj_rear")
        gap = (x - length - x[j]) if behind else (x[j] - length[j] - x)
        ok = (j >= 0) & (np.abs(x[j] - x) <= max_range)
        columns[f"{slot}_id"] = np.where(ok, track[j], -1)
        columns[f"{slot}_s"] = np.where(ok, gap, np.nan)
        columns[f"{slot}_v"] = np.where(ok, v[j], np.nan)
        columns[f"{slot}_dv"] = np.where(ok, v[j] - v, np.nan)
    df = pd.concat([df, pd.DataFrame(columns)], axis=1)
    return df.sort_values(["track", "t"], kind="stable").reset_index(drop=True)


def _flag_of(df: pd.DataFrame, ids: np.ndarray, flag: np.ndarray) -> np.ndarray:
    """Flag of vehicle ids[i] at the time of row i."""
    index = pd.MultiIndex.from_arrays([df["track"].to_numpy(), df["t"].to_numpy()])
    row = index.get_indexer(pd.MultiIndex.from_arrays([ids, df["t"].to_numpy()]))
    return (row >= 0) & flag[np.where(row >= 0, row, 0)]


def add_delayed(df: pd.DataFrame, tau: float, slots=SLOTS) -> pd.DataFrame:
    """Add the *_lag, *_ok and HISTORY columns, known at t - tau (seconds).

    df must be sorted by (track, t). tau must not be shorter than the smoothing window,
    otherwise delayed features and current acceleration share raw samples.
    """
    track = df["track"].to_numpy()
    t = df["t"].to_numpy()
    n = len(df)
    step = int(round(DT * 1000))

    def back(seconds):
        k = int(round(seconds / DT))
        j = np.arange(n) - k
        same = j >= 0
        j = np.where(same, j, 0)
        same &= (track[j] == track) & (t - t[j] == k * step)
        return j, same

    def lag(name, j, same):
        return np.where(same, df[name].to_numpy(float)[j], np.nan)

    error = df["error"].to_numpy(bool) if "error" in df else np.zeros(n, bool)
    j, same = back(tau)
    columns = {"v_lag": lag("v", j, same), "a_lag": lag("a", j, same)}
    for slot in slots:
        ids = df[f"{slot}_id"].to_numpy()
        ok = same & (ids[j] >= 0)
        if error.any():
            ok &= ~_flag_of(df, ids, error)[j]
        for field in ("s", "v", "dv"):
            columns[f"{slot}_{field}_lag"] = np.where(ok, df[f"{slot}_{field}"].to_numpy(float)[j], np.nan)
        columns[f"{slot}_ok"] = ok

    for i, offset in enumerate(EGO_OFFSETS):
        h, found = back(tau + offset)
        columns[f"h_a{i}"] = lag("a", h, found)
        columns[f"h_v{i}"] = lag("v", h, found)
    lead = df["lead_id"].to_numpy()
    history_ok = same & (lead[j] >= 0)
    for i, offset in enumerate(LEAD_OFFSETS):
        h, found = back(tau + offset)
        steady = found & (lead[h] == lead[j])
        columns[f"h_ls{i}"] = np.where(steady, df["lead_s"].to_numpy(float)[h], np.nan)
        columns[f"h_ldv{i}"] = np.where(steady, df["lead_dv"].to_numpy(float)[h], np.nan)
        history_ok &= steady

    span = int(round((tau + max(EGO_OFFSETS)) / DT))
    bad = error | (_flag_of(df, lead, error) if error.any() else False)
    total = np.concatenate([[0], np.cumsum(bad)])
    first = np.arange(n) - span
    history_ok &= back(tau + max(EGO_OFFSETS))[1]
    history_ok &= total[np.arange(n) + 1] - total[np.maximum(first, 0)] == 0
    columns["history_ok"] = history_ok
    return pd.concat([df.drop(columns=[c for c in columns if c in df]), pd.DataFrame(columns, index=df.index)], axis=1)
