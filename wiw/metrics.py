"""Evaluation shared by all models: scoring rows, one-step error, closed-loop rollout, bootstrap.

A model has name, tau (s), slots and predict(frame) returning one acceleration (m/s^2) per row.
frame holds only delayed inputs (plus the current speed v), so current acceleration and gaps
cannot leak. Rows of one call may come from unrelated times.
"""
from itertools import combinations

import numpy as np
import pandas as pd

from wiw.common import DT, EGO_OFFSETS, HISTORY, LEAD_OFFSETS, add_delayed

MAX_TAU = 1.5               # s, longest delay a model may use
PAST = max(EGO_OFFSETS)     # s, history read further back than tau
ACC_LIMITS = (-8.0, 5.0)    # m/s^2
WINDOW_STEPS = 101          # 10 s closed-loop window
BEHIND = ("follow", "adj_rear")
STEP_MS = int(round(DT * 1000))


def lag_steps(tau: float) -> int:
    k = int(round(tau / DT))
    if k < 1 or abs(k * DT - tau) > 1e-6:
        raise ValueError(f"tau must be a positive multiple of {DT} s, got {tau}")
    return k


def continues(df: pd.DataFrame) -> np.ndarray:
    """True where a row directly follows the previous one in the same track."""
    track = df["track"].to_numpy()
    t = df["t"].to_numpy()
    out = np.zeros(len(df), bool)
    out[1:] = (track[1:] == track[:-1]) & (t[1:] - t[:-1] == STEP_MS)
    return out


def run_length(link: np.ndarray) -> np.ndarray:
    """Number of linked rows before each row; link[i] ties row i to row i - 1."""
    index = np.arange(len(link))
    start = np.maximum.accumulate(np.where(link, 0, index))
    return index - start


def eligible(df: pd.DataFrame, max_tau: float = MAX_TAU) -> np.ndarray:
    """Rows used to fit and score every model, whatever its delay.

    df must be sorted by (track, t).
    """
    lead = df["lead_id"].to_numpy()
    finite = np.isfinite(df[["x", "v", "a"]].to_numpy(float)).all(axis=1)
    link = continues(df) & (lead >= 0) & finite
    link[1:] &= (lead[1:] == lead[:-1]) & finite[:-1]
    steady = run_length(link) >= lag_steps(max_tau + PAST)
    history_ok = delayed(df, max_tau, ())["history_ok"].to_numpy(bool)
    return df["valid"].to_numpy(bool) & finite & (lead >= 0) & steady & history_ok


def delayed(df: pd.DataFrame, tau: float, slots) -> pd.DataFrame:
    """common.add_delayed on the needed columns only."""
    lag_steps(tau)
    columns = ["track", "t", "lane", "v", "a", "lead_id", "lead_s", "lead_dv"]
    columns += ["error"] if "error" in df else []
    columns += [f"{slot}_{field}" for slot in slots for field in ("id", "s", "v", "dv")]
    return add_delayed(df[list(dict.fromkeys(columns))], tau, slots)


def feature_names(slots) -> list:
    names = ["track", "t", "lane", "v", "v_lag", "a_lag", *HISTORY]
    return names + [f"{slot}_{field}" for slot in slots for field in ("s_lag", "v_lag", "dv_lag", "ok")]


def features(df: pd.DataFrame, rows: np.ndarray, tau: float, slots) -> pd.DataFrame:
    """Input frame of predict for the rows in the boolean mask."""
    return delayed(df, tau, slots).loc[rows, feature_names(slots)].reset_index(drop=True)


def clip_acceleration(a) -> np.ndarray:
    a = np.asarray(a, float)
    if not np.isfinite(a).all():
        raise ValueError("a model returned a non-finite acceleration")
    return np.clip(a, *ACC_LIMITS)


def one_step_errors(model, df: pd.DataFrame, rows: np.ndarray, frame=None) -> np.ndarray:
    """Predicted minus recorded acceleration on the selected rows."""
    if frame is None:
        frame = features(df, rows, model.tau, model.slots)
    predicted = clip_acceleration(model.predict(frame[feature_names(model.slots)]))
    return predicted - df["a"].to_numpy(float)[rows]


def segments(df: pd.DataFrame, rows: np.ndarray, min_steps: int, max_steps: int):
    """Cut runs of selected rows into pieces of min_steps to max_steps rows.

    Returns (first rows, lengths).
    """
    link = continues(df) & rows
    link[1:] &= rows[:-1]
    first = np.flatnonzero(rows & ~link)
    last = np.flatnonzero(rows & ~np.append(link[1:], False))
    starts, lengths = [], []
    for a, b in zip(first, last):
        for start in range(a, b + 1, max_steps):
            length = min(max_steps, b + 1 - start)
            if length >= min_steps:
                starts.append(start)
                lengths.append(length)
    return np.array(starts, int), np.array(lengths, int)


def prepare_windows(df: pd.DataFrame, starts, lengths, tau: float, slots, lagged=None) -> dict:
    """Recorded arrays (windows, steps) needed for the simulation.

    x_all, v_all and a_past also hold tau + 2 s of history. Short windows are padded and masked.
    """
    starts = np.asarray(starts, int)
    lengths = np.broadcast_to(np.asarray(lengths, int), starts.shape)
    if len(starts) == 0:
        raise ValueError("no window to simulate")
    k, past = lag_steps(tau), lag_steps(tau + PAST)
    steps = int(lengths.max())
    step = np.arange(-past, steps)
    every = starts[:, None] + np.minimum(step[None, :], lengths[:, None] - 1)
    rows = every[:, past:]
    track = df["track"].to_numpy()
    t = df["t"].to_numpy()
    before = starts - past
    if (before < 0).any() or (track[before] != track[starts]).any() or (t[starts] - t[before] != past * STEP_MS).any():
        raise ValueError("a window starts without enough recorded history for this tau")
    x = df["x"].to_numpy(float)
    v = df["v"].to_numpy(float)
    a = df["a"].to_numpy(float)
    a_past = a[every[:, :past]]
    if not np.isfinite(a_past).all():
        raise ValueError("a window starts with a non-finite acceleration history")
    if lagged is None:
        lagged = delayed(df, tau, slots)
    recorded = {name: lagged[name].to_numpy()[rows] for name in feature_names(slots)}
    if "lead" in slots and not recorded["lead_ok"].all():
        raise ValueError("a window has rows without a delayed leader")
    out = {
        "k": k, "past": past, "slots": tuple(slots), "rows": rows, "lengths": np.array(lengths),
        "mask": step[None, past:] < lengths[:, None],
        "x_all": x[every], "v_all": v[every], "x": x[rows], "v": v[rows],
        "a_past": a_past, "recorded": recorded,
    }
    if "lead_s" in df:
        out["lead_s"] = df["lead_s"].to_numpy(float)[rows]
    return out


def simulate(accel, windows: dict):
    """Simulate the ego vehicle with recorded neighbors and return (x, v).

    Delayed ego quantities, history included, come from the simulated trajectory.
    """
    k, past = windows["k"], windows["past"]
    recorded = windows["recorded"]
    x_rec, v_rec = windows["x_all"], windows["v_all"]
    n, steps = windows["rows"].shape
    x = x_rec.copy()
    v = v_rec.copy()
    acc = np.empty_like(v)
    acc[:, :past] = windows["a_past"]
    ego = [(i, int(round(o / DT))) for i, o in enumerate(EGO_OFFSETS)]
    lead = [(i, int(round(o / DT))) for i, o in enumerate(LEAD_OFFSETS)]
    for step in range(steps - 1):
        now = past + step
        then = now - k
        frame = {name: recorded[name][:, step] for name in ("track", "t", "lane")}
        frame["v"] = v[:, now]
        frame["v_lag"] = v[:, then]
        frame["a_lag"] = acc[:, then]
        for i, o in ego:
            frame[f"h_a{i}"] = acc[:, then - o]
            frame[f"h_v{i}"] = v[:, then - o]
        for i, o in lead:
            j = then - o
            frame[f"h_ls{i}"] = recorded[f"h_ls{i}"][:, step] - (x[:, j] - x_rec[:, j])
            frame[f"h_ldv{i}"] = recorded[f"h_ldv{i}"][:, step] - (v[:, j] - v_rec[:, j])
        shift = x[:, then] - x_rec[:, then]
        for slot in windows["slots"]:
            sign = 1.0 if slot in BEHIND else -1.0
            speed = recorded[f"{slot}_v_lag"][:, step]
            frame[f"{slot}_s_lag"] = recorded[f"{slot}_s_lag"][:, step] + sign * shift
            frame[f"{slot}_v_lag"] = speed
            frame[f"{slot}_dv_lag"] = speed - v[:, then]
            frame[f"{slot}_ok"] = recorded[f"{slot}_ok"][:, step]
        a = clip_acceleration(accel(frame))
        v[:, now + 1] = np.maximum(v[:, now] + a * DT, 0.0)
        acc[:, now] = (v[:, now + 1] - v[:, now]) / DT  # applied value, since speed stays >= 0
        x[:, now + 1] = x[:, now] + 0.5 * (v[:, now] + v[:, now + 1]) * DT
    return x[:, past:], v[:, past:]


def rollout(model, df: pd.DataFrame, starts, lengths=WINDOW_STEPS, lagged=None) -> dict:
    """Closed-loop simulation on windows of df, with speed and gap errors.

    Errors are simulated minus recorded; the gap error is minus the position error.
    """
    windows = prepare_windows(df, starts, lengths, model.tau, model.slots, lagged)
    x, v = simulate(lambda frame: model.predict(pd.DataFrame(frame)), windows)
    mask = windows["mask"][:, 1:]
    gap_error = windows["x"] - x
    out = {
        "x": x, "v": v, "mask": mask,
        "speed_error": np.where(mask, (v - windows["v"])[:, 1:], 0.0),
        "gap_error": np.where(mask, gap_error[:, 1:], 0.0),
        "track": df["track"].to_numpy()[windows["rows"][:, 0]],
    }
    if "lead_s" in windows:
        gap = windows["lead_s"] + gap_error
        out["collision"] = ((gap[:, 1:] <= 0) & mask).any(axis=1)
    return out


def block_sums(sq_errors: np.ndarray, blocks: np.ndarray, counts=None):
    """Sum of squared errors and number of errors in each block (track)."""
    _, code = np.unique(blocks, return_inverse=True)
    counts = np.ones(len(sq_errors)) if counts is None else counts
    return np.bincount(code, weights=sq_errors), np.bincount(code, weights=counts)


def bootstrap_rmse(sq_errors: dict, blocks, counts=None, n_boot: int = 1000, seed: int = 0, level: float = 0.95):
    """Paired bootstrap of RMSE over blocks. Returns (scores, differences).

    sq_errors maps model name to squared errors, or to sums with counts steps each.
    """
    rng = np.random.default_rng(seed)
    names = list(sq_errors)
    sums = []
    for name in names:
        s, n = block_sums(sq_errors[name], blocks, counts)
        sums.append(s)
    sums = np.array(sums)
    m = len(n)
    samples = np.empty((n_boot, len(names)))
    for b in range(n_boot):
        weight = np.bincount(rng.integers(0, m, m), minlength=m)
        samples[b] = np.sqrt(sums @ weight / (n @ weight))
    point = np.sqrt(sums.sum(axis=1) / n.sum())
    q = [(1 - level) / 2, (1 + level) / 2]
    scores = []
    for i, name in enumerate(names):
        lo, hi = np.quantile(samples[:, i], q)
        scores.append(dict(model=name, rmse=point[i], lo=lo, hi=hi, n=int(n.sum()), n_tracks=m))
    differences = []
    for i, j in combinations(range(len(names)), 2):
        lo, hi = np.quantile(samples[:, i] - samples[:, j], q)
        differences.append(dict(model_a=names[i], model_b=names[j], diff=point[i] - point[j], lo=lo, hi=hi))
    columns = ["model_a", "model_b", "diff", "lo", "hi"]
    return pd.DataFrame(scores), pd.DataFrame(differences, columns=columns)


def evaluate(models, df: pd.DataFrame, rows: np.ndarray, window_steps: int = WINDOW_STEPS,
             n_boot: int = 1000, seed: int = 0):
    """Score all models on the same rows and windows. Returns (scores, differences).

    Units: accel_1step m/s^2, speed_sim m/s, gap_sim m. diff is model_a minus model_b.
    """
    if len({model.name for model in models}) != len(models):
        raise ValueError("model names must be distinct")
    lagged = {}
    for tau in {model.tau for model in models}:
        slots = dict.fromkeys(s for model in models if model.tau == tau for s in model.slots)
        lagged[tau] = delayed(df, tau, tuple(slots))
    frames = {tau: table.loc[rows].reset_index(drop=True) for tau, table in lagged.items()}
    one_step = {m.name: one_step_errors(m, df, rows, frames[m.tau]) ** 2 for m in models}
    tables = {"accel_1step": bootstrap_rmse(one_step, df["track"].to_numpy()[rows], n_boot=n_boot, seed=seed)}

    starts, lengths = segments(df, rows, window_steps, window_steps)
    collisions = {}
    if len(starts):
        speed, gap = {}, {}
        for model in models:
            run = rollout(model, df, starts, lengths, lagged[model.tau])
            speed[model.name] = (run["speed_error"] ** 2).sum(axis=1)
            gap[model.name] = (run["gap_error"] ** 2).sum(axis=1)
            if "collision" in run:
                collisions[model.name] = run["collision"].mean()
        for metric, errors in (("speed_sim", speed), ("gap_sim", gap)):
            tables[metric] = bootstrap_rmse(errors, run["track"], counts=run["mask"].sum(axis=1),
                                            n_boot=n_boot, seed=seed)

    scores, differences = [], []
    for metric, (score, difference) in tables.items():
        score.insert(0, "metric", metric)
        difference.insert(0, "metric", metric)
        score["n_windows"] = 0 if metric == "accel_1step" else len(starts)
        if metric == "gap_sim":
            score["collision_share"] = score["model"].map(collisions)
        scores.append(score)
        differences.append(difference)
    return pd.concat(scores, ignore_index=True), pd.concat(differences, ignore_index=True)
