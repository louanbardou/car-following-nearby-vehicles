"""Build the cleaned trajectory tables from the raw NGSIM pages.

Usage: python -m wiw.data [i-80 us-101] [--window 1.5] [--causal] [--compare-filters]
"""
import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap

from wiw.common import BASE_COLUMNS, DT, SLOTS, add_neighbors, kinematics

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data" / "raw"
OUT = ROOT / "data" / "processed"
FIGURE = ROOT / "results" / "figures" / "spacetime_i80.png"

FOOT = 0.3048
STEP = 100  # ms
SITES = ("i-80", "us-101")
EXPECTED_ROWS = {"i-80": 4_566_387, "us-101": 4_802_933}
MAIN_LANES = {"i-80": (1, 2, 3, 4, 5, 6), "us-101": (1, 2, 3, 4, 5)}
HOV_LANE = {"i-80": 1, "us-101": None}

WINDOW = 0.9  # s, smoothing window
LC_HALF = 3000  # ms excluded on each side of a lane change
ERROR_HALF = 1000  # ms excluded on each side of a jump or overlap
KINEMATICS_HALF = 500  # ms excluded on each side of an implausible v or a
JUMP_SPEED = 40.0  # m/s, faster steps between two frames are jumps
BACKWARD = -0.5  # m per frame, larger steps against traffic are jumps
A_RANGE = (-8.0, 5.0)  # m/s^2, plausible accelerations
V_RANGE = (-0.5, 40.0)  # m/s, plausible speeds
END_MARGIN = 50.0  # m, kept away from both ends of the observed section
VAL_SECONDS = 300
GAP_SECONDS = 120
END_ZONE = 20.0  # m, a vehicle seen this close to an end entered or left there
SAME_X, SAME_Y = 4.0, 1.5  # m, two recordings of one vehicle in overlapping periods


def load_raw(site: str) -> pd.DataFrame:
    files = sorted((RAW / site).glob("part_*.csv.gz"))
    if not files:
        raise FileNotFoundError(f"no pages in {RAW / site}")
    raw = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    raw = raw.drop(columns="location")
    expected = EXPECTED_ROWS[site]
    status = "complete" if len(raw) == expected else "INCOMPLETE"
    print(f"{site}: {len(files)} pages, {len(raw)} rows of {expected} ({status})")
    return raw


def to_si(raw: pd.DataFrame) -> pd.DataFrame:
    """Rename columns, feet to meters."""
    return pd.DataFrame({
        "vehicle_id": raw["vehicle_id"],
        "frame": raw["frame_id"],
        "total_frames": raw["total_frames"],
        "t": raw["global_time"].astype(np.int64),
        "lane": raw["lane_id"],
        "x": raw["local_y"] * FOOT,
        "y": raw["local_x"] * FOOT,
        "length": raw["v_length"] * FOOT,
        "vclass": raw["v_class"],
        "v_given": raw["v_vel"] * FOOT,
        "a_given": raw["v_acc"] * FOOT,
        "preceding": raw["preceding"],
    })


def add_periods(df: pd.DataFrame) -> pd.DataFrame:
    """Frame numbers restart in each recording, so t - 100 * frame identifies it."""
    offset = df["t"] - STEP * df["frame"]
    return df.assign(period=np.unique(offset, return_inverse=True)[1])


def twice_recorded(a: pd.DataFrame, b: pd.DataFrame, min_rows: int = 50) -> int:
    """Count the vehicles of b also seen in a (same position at the same time)."""
    both = a.merge(b, on=["t", "lane"], suffixes=("_a", "_b"))
    same = both[((both["x_a"] - both["x_b"]).abs() < SAME_X) & ((both["y_a"] - both["y_b"]).abs() < SAME_Y)]
    pairs = same.groupby(["vehicle_id_a", "vehicle_id_b"]).size()
    return pairs[pairs >= min_rows].index.get_level_values("vehicle_id_b").nunique()


def remove_duplicates(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Drop repeated records and number the vehicles (column veh).

    The same (period, vehicle_id) with another length or frame count is another vehicle.
    """
    counts = {}
    n = len(df)
    df = df.drop_duplicates()
    counts["exact_duplicate_rows"] = n - len(df)

    vehicle = ["period", "vehicle_id", "total_frames", "length"]
    ids = df[["period", "vehicle_id", "t"]]
    shared = ids.duplicated(keep=False)
    counts["rows_sharing_period_id_time"] = int(shared.sum())
    counts["rows_sharing_id_time_across_periods"] = int(
        df[["vehicle_id", "t"]].duplicated(keep=False).sum() - shared.sum())
    counts["period_ids_with_several_vehicles"] = int(
        (df[vehicle].drop_duplicates().groupby(["period", "vehicle_id"]).size() > 1).sum())

    n = len(df)
    df = df.drop_duplicates(vehicle + ["t", "x", "y", "lane"])
    counts["same_record_other_fields_differ"] = n - len(df)
    n = len(df)
    df = df.drop_duplicates(vehicle + ["t"])
    counts["conflicting_positions_dropped"] = n - len(df)
    counts["rows_same_place_two_vehicles"] = int(df.duplicated(["period", "t", "x", "y"]).sum())

    start = df.groupby("period")["t"].min().sort_values()
    cut = np.zeros(len(df), bool)
    for period, later in zip(start.index[:-1], start.index[1:]):
        inside = (df["period"] == period).to_numpy() & (df["t"] >= start[later]).to_numpy()
        counts[f"overlap_s_periods_{period}_{later}"] = max(
            0.0, (df.loc[df["period"] == period, "t"].max() - start[later]) / 1000 + DT)
        if inside.any():
            counts[f"vehicles_recorded_twice_{period}_{later}"] = twice_recorded(
                df[inside], df[df["period"] == later])
        cut |= inside
    counts["rows_cut_from_period_overlap"] = int(cut.sum())
    df = df[~cut]

    df = df.assign(veh=df.groupby(vehicle, sort=True).ngroup())
    df = df.sort_values(["veh", "t"], kind="stable").reset_index(drop=True)
    return df, counts


def segment_starts(veh: np.ndarray, t: np.ndarray, x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Segment starts and rows after a position jump. Sorted by (veh, t)."""
    new = np.ones(len(t), bool)
    jump = np.zeros(len(t), bool)
    step = np.diff(x)
    continuous = (veh[1:] == veh[:-1]) & (np.diff(t) == STEP)
    jump[1:] = continuous & ((step > JUMP_SPEED * DT) | (step < BACKWARD))
    new[1:] = ~continuous | jump[1:]
    return new, jump


def smooth(df: pd.DataFrame, window: float, causal: bool) -> pd.DataFrame:
    """Recompute x, v, a on each segment and mark the filter edges."""
    new, jump = segment_starts(df["veh"].to_numpy(), df["t"].to_numpy(), df["x"].to_numpy())
    bounds = np.append(np.flatnonzero(new), len(df))
    raw = df["x"].to_numpy()
    x, v, a = (np.full(len(df), np.nan) for _ in range(3))
    edge = np.zeros(len(df), bool)
    w = int(round(window / DT)) | 1
    for i, j in zip(bounds[:-1], bounds[1:]):
        x[i:j], v[i:j], a[i:j] = kinematics(raw[i:j], window=window, causal=causal)
        if causal:
            edge[i:min(i + w - 1, j)] = True
        else:
            edge[i:min(i + w // 2, j)] = True
            edge[max(j - w // 2, i):j] = True
    edge |= np.isnan(v)
    x = np.where(np.isnan(x), raw, x)
    return df.assign(x_raw=raw, x=x, v=v, a=a, edge=edge, jump=jump)


def row_key(group, t) -> np.ndarray:
    """One integer per (group, time), increasing with group then time."""
    return np.asarray(group, np.int64) * 10**13 + np.asarray(t, np.int64)


def near(group, t, event, half: int) -> np.ndarray:
    """True for rows within +-half ms of an event of the same group."""
    key = row_key(group, t)
    events = np.sort(key[np.asarray(event, bool)])
    return np.searchsorted(events, key + half, side="right") > np.searchsorted(events, key - half)


def add_lane_changes(df: pd.DataFrame) -> pd.DataFrame:
    """Mark lane changes and the 3 s around them. df sorted by (veh, t)."""
    # all lanes, so that merges from ramps count
    veh = df["veh"].to_numpy()
    lane = df["lane"].to_numpy()
    after = np.zeros(len(df), bool)
    after[1:] = (veh[1:] == veh[:-1]) & (lane[1:] != lane[:-1])
    before = np.zeros(len(df), bool)
    before[:-1] = after[1:]
    return df.assign(lc_edge=after | before, lc=near(veh, df["t"], after, LC_HALF))


def keep_main_lanes(df: pd.DataFrame, site: str) -> pd.DataFrame:
    """Keep the main lanes and give each continuous piece a track id."""
    df = df[df["lane"].isin(MAIN_LANES[site])].reset_index(drop=True)
    new, _ = segment_starts(df["veh"].to_numpy(), df["t"].to_numpy(), df["x_raw"].to_numpy())
    return df.assign(track=np.cumsum(new) - 1, site=site)


def neighbor_rows(df: pd.DataFrame, slot: str) -> np.ndarray:
    """Row of the neighbor in slot at the same time, -1 if none. Sorted by (track, t)."""
    key = row_key(df["track"], df["t"])
    ids = df[f"{slot}_id"].to_numpy()
    j = np.searchsorted(key, row_key(ids, df["t"]))
    return np.where(ids >= 0, np.minimum(j, len(df) - 1), -1)


def take(values: np.ndarray, j: np.ndarray) -> np.ndarray:
    """Boolean column of the neighbor, False where there is none."""
    return np.where(j >= 0, values[j], False)


def add_slot_flags(df: pd.DataFrame) -> pd.DataFrame:
    """Add <slot>_lc: a lane change within 3 s by the neighbor, or into or out of the slot."""
    veh, t = df["veh"].to_numpy(), df["t"].to_numpy()
    own, edge = df["lc"].to_numpy(), df["lc_edge"].to_numpy()
    columns = {}
    for slot in SLOTS:
        j = neighbor_rows(df, slot)
        moved = near(veh, t, take(edge, j), LC_HALF)
        columns[f"{slot}_lc"] = take(own, j) | moved
    return df.assign(**columns)


def add_errors(df: pd.DataFrame) -> pd.DataFrame:
    """Flag jumps, same-lane overlaps and implausible v or a."""
    veh, t = df["veh"].to_numpy(), df["t"].to_numpy()
    v, a = df["v"].to_numpy(), df["a"].to_numpy()
    overlap = (df["lead_s"] <= 0) | (df["follow_s"] <= 0)
    implausible = ~df["edge"] & ((a < A_RANGE[0]) | (a > A_RANGE[1]) | (v < V_RANGE[0]) | (v > V_RANGE[1]))
    columns = {
        "err_jump": near(veh, t, df["jump"], ERROR_HALF),
        "err_overlap": near(veh, t, overlap, ERROR_HALF),
        "err_kinematics": near(veh, t, implausible, KINEMATICS_HALF),
    }
    columns["error"] = columns["err_jump"] | columns["err_overlap"] | columns["err_kinematics"]
    return df.assign(**columns)


def section_limits(df: pd.DataFrame) -> tuple[float, float]:
    """Typical first and last observed position of vehicles that cross the section."""
    ends = df.groupby(["period", "veh"])["x_raw"].agg(["first", "last"])
    return float(ends["first"].median()), float(ends["last"].median())


def coverage(df: pd.DataFrame, site: str, limits: tuple[float, float]) -> dict:
    """Time window of each period in which every vehicle on the section is recorded.

    Only vehicles that entered while filming are recorded, hence the trimmed ends.
    """
    lanes = [lane for lane in MAIN_LANES[site] if lane != HOV_LANE[site]]
    ends = df.groupby(["period", "veh"]).agg(
        x0=("x_raw", "first"), x1=("x_raw", "last"), t0=("t", "first"), t1=("t", "last"),
        lane0=("lane", "first"), lane1=("lane", "last"))
    windows = {}
    for period, part in ends.groupby(level="period"):
        entered = part[(part["x0"] < limits[0] + END_ZONE) & part["lane0"].isin(lanes)]
        left = part[(part["x1"] > limits[1] - END_ZONE) & part["lane1"].isin(lanes)]
        if len(entered) and len(left):
            windows[period] = (int(left.groupby("lane1")["t1"].min().max()),
                               int(entered.groupby("lane0")["t0"].max().min()))
        else:
            windows[period] = (0, -1)
    return windows


def in_windows(windows: dict, period: np.ndarray, t: np.ndarray) -> np.ndarray:
    inside = np.zeros(len(t), bool)
    for p, (first, last) in windows.items():
        inside |= (period == p) & (t >= first) & (t <= last)
    return inside


def assign_split(site: str, period: np.ndarray, t: np.ndarray,
                 covered: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Split labels and the gap rows before val.

    i-80: last period is test, val is the end of the covered time before it.
    """
    if site != "i-80":
        return np.full(len(t), "external", dtype=object), np.zeros(len(t), bool)
    last = period.max()
    earlier = (period < last) & covered
    val_end = t[earlier].max() if earlier.any() else t.min()
    val_start = val_end - VAL_SECONDS * 1000
    split = np.where(period == last, "test", np.where(t >= val_start, "val", "train")).astype(object)
    gap = (period < last) & (t >= val_start - GAP_SECONDS * 1000) & (t < val_start)
    return split, gap


def exclusion_rules(df: pd.DataFrame, limits: tuple[float, float]) -> dict:
    """Mask of the rows rejected by each rule, in report order."""
    j = neighbor_rows(df, "lead")
    has_lead = j >= 0
    finite = np.isfinite(df[["v", "a"]]).all(axis=1).to_numpy()
    lead_finite = np.isfinite(df[["lead_s", "lead_v"]]).all(axis=1).to_numpy()
    x = df["x"].to_numpy()
    edge, error = df["edge"].to_numpy(), df["error"].to_numpy()
    return {
        "smoothing_edge": edge | ~finite,
        "incomplete_coverage": ~df["covered"].to_numpy(),
        "section_end": (x < limits[0] + END_MARGIN) | (x > limits[1] - END_MARGIN),
        "no_leader": ~has_lead,
        "leader_smoothing_edge": has_lead & (take(edge, j) | ~lead_finite),
        "ego_lane_change": df["lc"].to_numpy(),
        "leader_lane_change": df["lead_lc"].to_numpy(),
        "ego_tracking_error": error,
        "leader_tracking_error": take(error, j),
        "split_gap": df["gap"].to_numpy(),
    }


def build(site: str, raw: pd.DataFrame | None = None, window: float = WINDOW,
          causal: bool = False) -> tuple[pd.DataFrame, dict]:
    """Cleaned table of one site and a report of counts."""
    raw = load_raw(site) if raw is None else raw
    df, counts = remove_duplicates(add_periods(to_si(raw)))
    report = {"raw_rows": len(raw), **counts}

    df = smooth(df, window, causal)
    report["position_jumps"] = int(df["jump"].sum())
    report["negative_speed_rows_set_to_0"] = int((df["v"] < 0).sum())
    df = add_lane_changes(df)
    limits = section_limits(df)
    report["section_start_m"], report["section_end_m"] = limits
    windows = coverage(df, site, limits)
    for period, (first, last) in windows.items():
        start = df.loc[df["period"] == period, "t"].min()
        report[f"covered_s_period_{period}"] = (round((first - start) / 1000, 1),
                                                round((last - start) / 1000, 1))

    n = len(df)
    df = keep_main_lanes(df, site)
    report["rows_outside_main_lanes"] = n - len(df)
    df = add_neighbors(df)
    df = add_slot_flags(df)
    df = add_errors(df)
    df["v"] = df["v"].clip(lower=0)
    # clipping changes the speed of a few neighbors as well
    for slot in SLOTS:
        df[f"{slot}_v"] = df[f"{slot}_v"].clip(lower=0)
        df[f"{slot}_dv"] = df[f"{slot}_v"] - df["v"]

    period, t = df["period"].to_numpy(), df["t"].to_numpy()
    df["covered"] = in_windows(windows, period, t)
    df["split"], df["gap"] = assign_split(site, period, t, df["covered"].to_numpy())
    rules = exclusion_rules(df, limits)
    usable = ~np.logical_or.reduce(list(rules.values()))
    hov = (df["lane"] == HOV_LANE[site]).to_numpy()
    df["valid"] = usable & ~hov
    df["valid_hov"] = usable & hov

    report["rows"] = len(df)
    report["tracks"] = int(df["track"].nunique())
    report["vehicle_records"] = int(df["veh"].nunique())
    report.update(summarize(df, rules, hov))
    df = df.rename(columns={"veh": "vehicle"})
    neighbors = [f"{slot}_{field}" for slot in SLOTS for field in ("id", "s", "v", "dv", "lc")]
    extra = ["vehicle", "vehicle_id", "vclass", "lc", "error", "covered", "valid_hov"]
    return df[list(BASE_COLUMNS) + neighbors + extra], report


def summarize(df: pd.DataFrame, rules: dict, hov: np.ndarray) -> dict:
    """Exclusion shares, agreement with "preceding" and basic statistics."""
    general = ~hov
    out = {"hov_rows": int(hov.sum()), "general_lane_rows": int(general.sum())}

    remaining = general.copy()
    for name, rule in rules.items():
        out[f"excluded_alone_{name}"] = float(rule[general].mean())
        out[f"excluded_in_order_{name}"] = float((remaining & rule).sum() / general.sum())
        remaining &= ~rule
    for name in ("err_jump", "err_overlap", "err_kinematics", "error"):
        out[f"share_{name}"] = float(df[name].mean())
    out["lead_gap_nonpositive_rows"] = int((df["lead_s"] <= 0).sum())

    j = neighbor_rows(df, "lead")
    ids = df["vehicle_id"].to_numpy()
    ours = np.where(j >= 0, ids[j], 0)
    given = df["preceding"].to_numpy()
    valid = df["valid"].to_numpy()
    def share(rows, mask):
        return float(rows[mask].mean()) if mask.any() else float("nan")

    for name, mask in (("all", np.ones(len(df), bool)), ("valid", valid)):
        both = mask & (ours > 0) & (given > 0)
        out[f"preceding_agreement_both_present_{name}"] = share(ours == given, both)
        out[f"preceding_agreement_{name}"] = share(ours == given, mask)
        out[f"preceding_only_given_{name}"] = share((given > 0) & (ours == 0), mask)
        out[f"preceding_only_ours_{name}"] = share((given == 0) & (ours > 0), mask)

    out["valid_rows"] = int(valid.sum())
    out["valid_share"] = float(valid.mean())
    out["valid_hov_rows"] = int(df["valid_hov"].sum())
    for split, part in df.groupby("split"):
        out[f"split_{split}_rows"] = len(part)
        out[f"split_{split}_valid_rows"] = int(part["valid"].sum())
        out[f"split_{split}_valid_share"] = float(part["valid"].mean())
        out[f"split_{split}_valid_vehicles"] = int(part.loc[part["valid"], "veh"].nunique())
    if valid.any() and (df["split"] == "test").any():
        times = df[valid].groupby("split")["t"].agg(["min", "max"])
        for first, second in (("train", "val"), ("val", "test")):
            if first in times.index and second in times.index:
                out[f"seconds_between_{first}_and_{second}"] = float(
                    (times.loc[second, "min"] - times.loc[first, "max"]) / 1000)
    in_train = set(df.loc[df["valid"] & (df["split"] == "train"), "veh"])
    for other in ("val", "test"):
        shared = in_train & set(df.loc[df["valid"] & (df["split"] == other), "veh"])
        out[f"vehicles_valid_in_train_and_{other}"] = len(shared)

    for name, mask in (("all", np.ones(len(df), bool)), ("valid", valid)):
        for column in ("v", "a", "lead_s"):
            values = df.loc[mask, column].dropna()
            q = values.quantile([0.01, 0.5, 0.99])
            out[f"{column}_{name}_mean_sd_p1_p50_p99"] = [
                round(float(s), 3) for s in (values.mean(), values.std(), *q)]
    return out


def compare_filters(raw: pd.DataFrame, windows=(0.5, 0.9, 1.5, 2.1)) -> pd.DataFrame:
    """Compare the recomputed acceleration across filters."""
    df, _ = remove_duplicates(add_periods(to_si(raw)))
    rows = []

    def row(name, a, extra):
        share = np.mean((a < A_RANGE[0]) | (a > A_RANGE[1]))
        rows.append({"filter": name, "sd_a": a.std(), "p99_abs_a": np.quantile(np.abs(a), 0.99),
                     "implausible_%": 100 * share, "abs_a_over_3_%": 100 * np.mean(np.abs(a) > 3), **extra})

    given = df["a_given"].to_numpy()
    clipped = np.mean(np.abs(given) >= 11.2 * FOOT - 1e-6)
    row("provided v_acc", given, {"at_clip_%": 100 * clipped})
    for causal in (False, True):
        for window in windows:
            s = smooth(df, window, causal)
            keep = ~s["edge"].to_numpy()
            a, t, veh = s["a"].to_numpy(), s["t"].to_numpy(), s["veh"].to_numpy()
            pair = keep[1:] & keep[:-1] & (veh[1:] == veh[:-1]) & (np.diff(t) == STEP)
            jerk = np.diff(a)[pair] / DT
            residual = (s["x"] - s["x_raw"]).to_numpy()[keep]
            row(f"{'causal' if causal else 'centered'} {window} s", a[keep],
                {"sd_jerk": jerk.std(), "rms_position_m": np.sqrt(np.mean(residual**2))})
    return pd.DataFrame(rows)


def plot_spacetime(df: pd.DataFrame, path: Path = FIGURE, lane: int = 2) -> None:
    """Space-time diagram of one lane, colored by speed."""
    ramp = ["#08203f", "#0d366b", "#1c5cab", "#2a78d6", "#5598e7", "#9ec5f4"]
    cmap = LinearSegmentedColormap.from_list("speed", ramp)
    part = df[(df["lane"] == lane) & df["v"].notna()]
    periods = sorted(part["period"].unique())
    start = {p: part.loc[part["period"] == p, "t"].min() for p in periods}
    duration = {p: (part.loc[part["period"] == p, "t"].max() - start[p]) / 60000 for p in periods}
    top = 3.6 * part["v"].quantile(0.98)

    fig, axes = plt.subplots(len(periods), 1, figsize=(10, 2.5 * len(periods) + 0.5),
                             squeeze=False, layout="constrained")
    for ax, period in zip(axes[:, 0], periods):
        p = part[part["period"] == period]
        points = ax.scatter((p["t"] - start[period]) / 60000, p["x"], c=3.6 * p["v"], cmap=cmap,
                            vmin=0, vmax=top, s=0.35, marker=".", linewidths=0, rasterized=True)
        clock = pd.to_datetime(start[period], unit="ms", utc=True).tz_convert("America/Los_Angeles")
        splits = " and ".join(s for s in ("train", "val", "test") if (p["split"] == s).any())
        ax.set_title(f"Period starting {clock:%H:%M} ({splits or p['split'].iloc[0]})",
                     loc="left", fontsize=10)
        ax.set_xlim(0, max(duration.values()))
        ax.set_ylim(0, part["x"].max())
        ax.set_ylabel("Position (m)")
        ax.spines[["top", "right"]].set_visible(False)
    axes[-1, 0].set_xlabel("Time since start of period (min)")
    bar = fig.colorbar(points, ax=axes[:, 0].tolist(), aspect=40, pad=0.015, extend="max")
    bar.set_label("Speed (km/h)")
    bar.outline.set_visible(False)
    fig.suptitle(f"I-80, lane {lane} (traffic moves upward)", fontsize=12)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=180)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sites", nargs="*", default=list(SITES))
    parser.add_argument("--causal", action="store_true", help="past-only smoothing, separate files")
    parser.add_argument("--window", type=float, default=WINDOW, help="smoothing window (s)")
    parser.add_argument("--compare-filters", action="store_true", help="only print the filter comparison")
    args = parser.parse_args()
    for site in args.sites:
        raw = load_raw(site)
        if args.compare_filters:
            print(compare_filters(raw).to_string(index=False, float_format="%.3f"))
            continue
        df, report = build(site, raw, window=args.window, causal=args.causal)
        del raw
        for name, value in report.items():
            print(f"  {name}: {round(value, 4) if isinstance(value, float) else value}")
        OUT.mkdir(parents=True, exist_ok=True)
        suffix = "_causal" if args.causal else ""
        if args.window != WINDOW:
            suffix += f"_w{args.window}"
        path = OUT / f"{site}{suffix}.parquet"
        partial = path.with_suffix(".parquet.tmp")
        df.to_parquet(partial, index=False)
        partial.replace(path)  # readers never see a half-written file
        print(f"wrote {path.relative_to(ROOT)}")
        if site == "i-80" and not suffix:
            plot_spacetime(df)
            print(f"wrote {FIGURE.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
