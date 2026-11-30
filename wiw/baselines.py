"""Baselines B0 to B3: fit on I-80 train, choose tau on validation, score the rest.

    python -m wiw.baselines [--data data/processed] [--out results/tables]
"""
import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import least_squares, lsq_linear

from wiw import metrics
from wiw.common import HISTORY, SLOTS

# every tau is longer than the 0.9 s centered smoothing window of the data
TAUS = (1.0, 1.2, 1.5)

# closed-loop calibration sample
SIM_TRACKS = 400
SIM_MIN_STEPS = 101     # 10 s
SIM_MAX_STEPS = 600     # 60 s

# B3
N_RESAMPLES = 100
Q_SELECT = 3            # groups kept per resample (first ones on the path)
THRESHOLD = 0.6         # selection frequency needed to enter the final model
MIN_GAP = 2.0           # m, floor for the inverse gap term


def ovrv(p, v, s, v_lead):
    """Gunter et al., eq. 3, with the ego speed also taken at t - tau."""
    k1, k2, eta, th = p
    return k1 * (s - eta - th * v) + k2 * (v_lead - v)


def idm(p, v, s, v_lead):
    """Intelligent driver model, whole state taken at t - tau."""
    v0, T, s0, a_max, b = p
    s = np.maximum(s, 0.5)
    desired = s0 + np.maximum(0.0, v * T + v * (v - v_lead) / (2 * np.sqrt(a_max * b)))
    return a_max * (1 - (v / v0) ** 4 - (desired / s) ** 2)


# optimizer bounds, usual range (flagged if outside) and start
LAWS = {
    "ovrv": dict(
        law=ovrv,
        names=("k1", "k2", "eta", "th"),
        lower=(1e-4, 0.0, 0.0, 0.0),
        upper=(2.0, 2.0, 30.0, 6.0),
        usual=((0.005, 1.0), (0.01, 1.5), (0.5, 20.0), (0.3, 4.0)),
        start=(0.05, 0.3, 5.0, 1.2),
    ),
    "idm": dict(
        law=idm,
        names=("v0", "T", "s0", "a_max", "b"),
        lower=(3.0, 0.05, 0.0, 0.05, 0.05),
        upper=(60.0, 6.0, 20.0, 8.0, 12.0),
        usual=((10.0, 45.0), (0.5, 3.0), (0.5, 8.0), (0.3, 4.0), (0.5, 5.0)),
        start=(25.0, 1.2, 2.0, 1.0, 2.0),
    ),
}


def apply_law(kind, p, frame):
    """Car-following acceleration from the state at t - tau."""
    names = ("v_lag", "lead_s_lag", "lead_v_lag")
    return LAWS[kind]["law"](p, *(np.asarray(frame[name], float) for name in names))


class Zero:
    """B0: no acceleration."""
    name = "B0"
    tau = TAUS[0]
    slots = ()

    def predict(self, frame):
        return np.zeros(len(frame["v"]))


class LeaderModel:
    """Car-following law using the leader only."""
    slots = ("lead",)

    def __init__(self, name, kind, params, tau):
        self.name, self.kind, self.tau = name, kind, tau
        self.params = np.asarray(params, float)

    def predict(self, frame):
        return apply_law(self.kind, self.params, frame)

    def flags(self):
        """Parameters stuck at a bound or outside their usual range."""
        spec = LAWS[self.kind]
        out = []
        for value, name, low, high, usual in zip(self.params, spec["names"], spec["lower"],
                                                 spec["upper"], spec["usual"]):
            if not np.isfinite(value):
                out.append(f"{name} undefined")
            elif abs(value - low) <= 1e-3 * (usual[0] - low) or abs(value - high) <= 1e-3 * (high - low):
                out.append(f"{name} at bound")
            elif not usual[0] <= value <= usual[1]:
                out.append(f"{name} outside usual range")
        return "; ".join(out)


def fit_ovrv_linear(v, s, v_lead, a, a_lag=None):
    """Bounded linear fit of a = k1 s + c0 + c2 v + k2 (v_lead - v) [+ c a_lag].

    Returns (k1, k2, eta, th[, c]).
    """
    terms = [s, np.ones_like(s), v, v_lead - v]
    lower = [1e-6, -np.inf, -np.inf, 0.0]
    upper = [2.0, 0.0, 0.0, 2.0]
    if a_lag is not None:
        terms.append(a_lag)
        lower.append(-1.0)
        upper.append(1.0)
    # c0 = -k1 eta and c2 = -k1 th <= 0, so eta and th stay non-negative
    r = np.linalg.qr(np.column_stack(terms + [a]), mode="r")
    k1, c0, c2, k2, *c = lsq_linear(r[:, :-1], r[:, -1], bounds=(lower, upper), method="bvls").x
    return np.array([k1, k2, -c0 / k1, -c2 / k1, *c])


def fit_nonlinear(kind, residual, starts):
    """Bounded least squares from several starts, keeping the best."""
    spec = LAWS[kind]
    lower, upper = np.array(spec["lower"]), np.array(spec["upper"])
    best = None
    for start in starts:
        start = np.clip(start, lower + 1e-6, upper - 1e-6)
        fit = least_squares(residual, start, bounds=(lower, upper),
                            x_scale=np.array(spec["start"]), max_nfev=200)
        if best is None or fit.cost < best.cost:
            best = fit
    return best.x


def fit_one_step(kind, frame, a):
    """Parameters minimizing the one-step acceleration error."""
    if kind == "ovrv":
        names = ("v_lag", "lead_s_lag", "lead_v_lag")
        return fit_ovrv_linear(*(frame[c].to_numpy(float) for c in names), a)

    def residual(p):
        return np.clip(apply_law(kind, p, frame), *metrics.ACC_LIMITS) - a

    return fit_nonlinear(kind, residual, [LAWS[kind]["start"]])


def sim_sample(df, rows, n_tracks=SIM_TRACKS, seed=0):
    """Closed-loop calibration segments from a random sample of tracks."""
    starts, lengths = metrics.segments(df, rows, SIM_MIN_STEPS, SIM_MAX_STEPS)
    if len(starts) == 0:
        raise ValueError("no training segment is long enough for closed-loop calibration")
    track = df["track"].to_numpy()[starts]
    tracks = np.unique(track)
    chosen = np.random.default_rng(seed).choice(tracks, min(n_tracks, len(tracks)), replace=False)
    keep = np.isin(track, chosen)
    return starts[keep], lengths[keep]


def fit_closed_loop(kind, df, starts, lengths, tau, start):
    """Parameters minimizing the mean squared error of the simulated speed."""
    windows = metrics.prepare_windows(df, starts, lengths, tau, ("lead",))
    mask = windows["mask"]

    def residual(p):
        _, v = metrics.simulate(lambda frame: apply_law(kind, p, frame), windows)
        return (v - windows["v"])[mask]

    return fit_nonlinear(kind, residual, [start, LAWS[kind]["start"]])


def sim_speed_rmse(model, df, rows):
    starts, lengths = metrics.segments(df, rows, metrics.WINDOW_STEPS, metrics.WINDOW_STEPS)
    run = metrics.rollout(model, df, starts, lengths)
    return np.sqrt((run["speed_error"] ** 2).sum() / run["mask"].sum())


def one_step_rmse(model, df, rows):
    return np.sqrt(np.mean(metrics.one_step_errors(model, df, rows) ** 2))


def calibrate(kind, label, df, train, val, taus=TAUS, n_tracks=SIM_TRACKS, seed=0):
    """Fit one-step and closed-loop versions, each choosing tau on its own validation error.

    Returns (step model, sim model, tau table).
    """
    starts, lengths = sim_sample(df, train, n_tracks, seed)
    a = df["a"].to_numpy(float)[train]
    best, table = {}, []
    for tau in taus:
        t0 = time.time()
        step = LeaderModel(f"{label}-step", kind,
                           fit_one_step(kind, metrics.features(df, train, tau, ("lead",)), a), tau)
        sim = LeaderModel(f"{label}-sim", kind,
                          fit_closed_loop(kind, df, starts, lengths, tau, step.params), tau)
        for model, score, criterion in ((step, one_step_rmse, "val_accel_1step"),
                                        (sim, sim_speed_rmse, "val_speed_sim")):
            value = score(model, df, val)
            table.append(dict(model=model.name, tau=tau, criterion=criterion, value=value,
                              **dict(zip(LAWS[kind]["names"], model.params))))
            if model.name not in best or value < best[model.name][0]:
                best[model.name] = (value, model)
        print(f"{label} tau={tau}: {table[-2]['value']:.4f} (1-step), {table[-1]['value']:.4f} (sim), "
              f"{time.time() - t0:.0f}s", flush=True)
    return best[f"{label}-step"][1], best[f"{label}-sim"][1], pd.DataFrame(table)


# B1h is the linear base (leader and history); B3 adds one group of terms per slot

BASE_TERMS = ("intercept", "lead_s_lag", "v_lag", "lead_dv_lag", "a_lag", *HISTORY)


def base_block(frame):
    """Columns of BASE_TERMS; the first N_PLAIN use no history."""
    v = np.asarray(frame["v_lag"], float)
    columns = [np.ones_like(v), np.asarray(frame["lead_s_lag"], float), v]
    columns += [np.asarray(frame[name], float) for name in BASE_TERMS[3:]]
    return np.column_stack(columns)


def slot_block(frame, slot):
    """Leader: non-linear terms. Other slots: presence, gap, relative speed (0 if empty)."""
    if slot == "lead":
        inverse = 1.0 / np.maximum(np.asarray(frame["lead_s_lag"], float), MIN_GAP)
        dv = np.asarray(frame["lead_dv_lag"], float)
        return np.column_stack([inverse, inverse * dv, np.asarray(frame["v_lag"], float) ** 2])
    ok = np.asarray(frame[f"{slot}_ok"], bool)
    s = np.where(ok, np.asarray(frame[f"{slot}_s_lag"], float), 0.0)
    dv = np.where(ok, np.asarray(frame[f"{slot}_dv_lag"], float), 0.0)
    return np.column_stack([ok.astype(float), s, dv])


N_BASE = len(BASE_TERMS)
N_PLAIN = 4             # intercept, leader gap, ego speed, relative speed
N_GROUP = 3


def base_size(gram):
    return gram.shape[-1] - 1 - N_GROUP * len(SLOTS)


def without_history(gram):
    """Gram matrices without a_lag and the history columns."""
    keep = np.delete(np.arange(gram.shape[-1]), np.arange(N_PLAIN, N_BASE))
    return gram[..., keep, :][..., keep]


def columns_of(groups, n_base=N_BASE):
    """Design columns of the base plus the given slots."""
    out = list(range(n_base))
    for slot in groups:
        first = n_base + N_GROUP * SLOTS.index(slot)
        out += range(first, first + N_GROUP)
    return out


class LinearModel:
    """Base plus some slot groups; len(coef) tells whether history is included."""

    def __init__(self, name, groups, coef, tau):
        self.name, self.groups, self.tau = name, tuple(groups), tau
        self.coef = np.asarray(coef, float)
        self.n_base = len(self.coef) - N_GROUP * len(self.groups)
        self.slots = tuple(s for s in SLOTS if s == "lead" or s in self.groups)

    def predict(self, frame):
        blocks = [base_block(frame)[:, :self.n_base]]
        blocks += [slot_block(frame, slot) for slot in self.groups]
        return np.hstack(blocks) @ self.coef


def track_grams(df, rows, tau):
    """Gram matrix of [base, all groups, a] for each track."""
    frame = metrics.features(df, rows, tau, SLOTS)
    z = np.hstack([base_block(frame)] + [slot_block(frame, slot) for slot in SLOTS]
                  + [df["a"].to_numpy(float)[rows][:, None]])
    track = frame["track"].to_numpy()
    cuts = np.flatnonzero(np.diff(track)) + 1
    return np.array([part.T @ part for part in np.split(z, cuts)])


def solve_scaled(g, c):
    """Solve the normal equations with rescaled columns."""
    scale = np.sqrt(np.diag(g))
    scale[scale == 0] = 1.0
    return np.linalg.lstsq(g / np.outer(scale, scale), c / scale, rcond=1e-12)[0] / scale


def fit_linear(name, gram, groups, tau):
    """Unpenalized fit of the base and given groups from a Gram matrix."""
    cols = columns_of(groups, base_size(gram))
    return LinearModel(name, groups, solve_scaled(gram[np.ix_(cols, cols)], gram[cols, -1]), tau)


def entry_order(gram, n_lambda=100, depth=1e-4, tol=1e-7, max_sweeps=1000):
    """Order in which slot groups enter a group lasso path (base unpenalized)."""
    p = N_GROUP * len(SLOTS)
    n_base = base_size(gram)
    n = gram[0, 0]
    g = gram / n
    base, rest = slice(0, n_base), slice(n_base, n_base + p)
    projected = np.column_stack([solve_scaled(g[base, base], g[base, j]) for j in range(n_base, n_base + p + 1)])
    s = g[rest, rest] - g[rest, base] @ projected[:, :p]
    c = g[rest, -1] - g[rest, base] @ projected[:, p]
    scale = np.sqrt(np.diag(g)[rest])
    scale[scale == 0] = 1.0

    transforms, index, size = [], [], 0
    for i in range(len(SLOTS)):
        cols = slice(N_GROUP * i, N_GROUP * (i + 1))
        values, vectors = np.linalg.eigh(s[cols, cols] / np.outer(scale[cols], scale[cols]))
        keep = values > 1e-8
        transforms.append(vectors[:, keep] / np.sqrt(values[keep]) / scale[cols][:, None])
        index.append(slice(size, size + keep.sum()))
        size += keep.sum()
    t = np.zeros((p, size))
    for i, (w, sl) in enumerate(zip(transforms, index)):
        t[N_GROUP * i:N_GROUP * (i + 1), sl] = w
    s, c = t.T @ s @ t, t.T @ c

    weight = np.array([np.sqrt(sl.stop - sl.start) for sl in index])
    active = [i for i in range(len(SLOTS)) if weight[i] > 0]
    largest = max(np.linalg.norm(c[index[i]]) / weight[i] for i in active)
    beta, gradient, order = np.zeros(size), c.copy(), []
    for lam in largest * np.geomspace(1.0, depth, n_lambda):
        for _ in range(max_sweeps):
            change = 0.0
            for i in active:
                sl = index[i]
                z = gradient[sl] + beta[sl]
                norm = np.linalg.norm(z)
                new = z * max(0.0, 1 - lam * weight[i] / norm) if norm > 0 else z
                delta = new - beta[sl]
                if delta.any():
                    gradient -= s[:, sl] @ delta
                    beta[sl] = new
                    change = max(change, np.abs(delta).max())
            if change < tol * largest:
                break
        norms = {i: np.linalg.norm(beta[index[i]]) / weight[i] for i in active}
        new = [i for i in active if norms[i] > 0 and SLOTS[i] not in order]
        order += [SLOTS[i] for i in sorted(new, key=lambda i: -norms[i])]
        if len(order) == len(active):
            break
    return order


def stability_selection(grams, n_resamples=N_RESAMPLES, seed=0):
    """Share of track half-samples where each slot is among the first q entries."""
    rng = np.random.default_rng(seed)
    m = len(grams)
    counts = np.zeros((len(SLOTS), len(SLOTS)))
    for _ in range(n_resamples):
        half = rng.choice(m, max(1, m // 2), replace=False)
        for rank, slot in enumerate(entry_order(grams[half].sum(axis=0))):
            counts[SLOTS.index(slot), rank:] += 1
    return pd.DataFrame(counts / n_resamples, index=pd.Index(SLOTS, name="slot"),
                        columns=[f"freq_q{q}" for q in range(1, len(SLOTS) + 1)])


def select_and_fit(name, grams, tau, n_resamples=N_RESAMPLES, seed=0):
    """Stability selection at one tau, then refit on the kept slots.

    Returns (model, frequency table, training Gram matrix).
    """
    frequency = stability_selection(grams, n_resamples, seed)
    frequency["selected"] = frequency[f"freq_q{Q_SELECT}"] >= THRESHOLD
    kept = [slot for slot in SLOTS if frequency.loc[slot, "selected"]]
    gram = grams.sum(axis=0)
    first = [columns_of([slot], base_size(gram))[-N_GROUP] for slot in SLOTS]
    frequency["present_share"] = [1.0 if slot == "lead" else gram[0, j] / gram[0, 0]
                                  for slot, j in zip(SLOTS, first)]
    return fit_linear(name, gram, kept, tau), frequency, gram


def training_grams(df, train, taus=TAUS):
    return {tau: track_grams(df, train, tau) for tau in taus}


def choose_tau(label, groups, df, val, grams):
    """Fit for each tau and keep the best on validation."""
    frames_rows = val
    best, table = None, []
    for tau, by_track in grams.items():
        model = fit_linear(label, by_track.sum(axis=0), groups, tau)
        value = one_step_rmse(model, df, frames_rows)
        table.append(dict(model=label, tau=tau, criterion="val_accel_1step", value=value))
        print(f"{label} tau={tau}: {value:.4f}", flush=True)
        if best is None or value < best[0]:
            best = (value, model)
    return best[1], pd.DataFrame(table)


def fit_b1h(df, train, val, taus=TAUS, grams=None):
    """B1h: linear model on BASE_TERMS. Returns (model, tau table)."""
    grams = training_grams(df, train, taus) if grams is None else grams
    return choose_tau("B1h", [], df, val, grams)


def fit_b3(df, train, val, taus=TAUS, n_resamples=N_RESAMPLES, seed=0, grams=None):
    """Choose tau with all groups, select slots, refit.

    Returns (model, frequency table, tau table, training Gram matrix).
    """
    grams = training_grams(df, train, taus) if grams is None else grams
    full, table = choose_tau("B3", SLOTS, df, val, grams)
    model, frequency, gram = select_and_fit("B3", grams[full.tau], full.tau, n_resamples, seed)
    return model, frequency, table, gram


def slot_drops(gram, tau, df, rows, n_boot=1000, seed=0):
    """Held-out RMSE increase when a slot is removed and the rest refit.

    "all_neighbors" removes every slot but the leader.
    """
    reduced = {slot: [s for s in SLOTS if s != slot] for slot in SLOTS}
    reduced["all_neighbors"] = ["lead"]
    track = df["track"].to_numpy()[rows]
    frame = metrics.features(df, rows, tau, SLOTS)
    full = metrics.one_step_errors(fit_linear("full", gram, SLOTS, tau), df, rows, frame) ** 2
    out = []
    for name, groups in reduced.items():
        without = metrics.one_step_errors(fit_linear("without", gram, groups, tau), df, rows, frame) ** 2
        scores, diff = metrics.bootstrap_rmse({"without": without, "full": full}, track, n_boot=n_boot, seed=seed)
        out.append(dict(slot=name, rmse_full=scores["rmse"][1], drop=diff["diff"][0],
                        drop_lo=diff["lo"][0], drop_hi=diff["hi"][0]))
    return pd.DataFrame(out)


def load(path):
    df = pd.read_parquet(path)
    return df.sort_values(["track", "t"], kind="stable").reset_index(drop=True)


def main(data="data/processed", out="results/tables", taus=TAUS, n_tracks=SIM_TRACKS,
         n_resamples=N_RESAMPLES, n_boot=1000, seed=0):
    data, out = Path(data), Path(out)
    source = data / "i-80.parquet"
    if not source.exists():
        raise SystemExit(f"{source} not found, nothing to fit")
    df = load(source)
    rows = metrics.eligible(df)
    split = df["split"].to_numpy()
    train, val, test = (rows & (split == name) for name in ("train", "val", "test"))
    for name, mask in (("train", train), ("val", val), ("test", test)):
        if not mask.any():
            raise SystemExit(f"no eligible row in split {name}")
        print(f"i-80 {name}: {mask.sum()} rows, {df.loc[mask, 'track'].nunique()} tracks")

    b1_step, b1_sim, b1_taus = calibrate("ovrv", "B1", df, train, val, taus, n_tracks, seed)
    b2_step, b2_sim, b2_taus = calibrate("idm", "B2", df, train, val, taus, n_tracks, seed)
    grams = training_grams(df, train, taus)
    b1h, h_taus = fit_b1h(df, train, val, grams=grams)
    b3, frequency, b3_taus, gram = fit_b3(df, train, val, n_resamples=n_resamples, seed=seed, grams=grams)
    # same tau and rows without history, to see what the control changes
    _, plain_frequency, plain_gram = select_and_fit(
        "B3-nohistory", without_history(grams[b3.tau]), b3.tau, n_resamples, seed)
    models = [Zero(), b1_step, b1_sim, b2_step, b2_sim, b1h, b3]
    variants = [("b3_slots", gram, frequency), ("b3_slots_nohistory", plain_gram, plain_frequency)]

    out.mkdir(parents=True, exist_ok=True)
    params = []
    for model in models[1:5]:
        flags = model.flags()
        if len(taus) > 1 and model.tau in (min(taus), max(taus)):
            flags = "; ".join(filter(None, [flags, "tau at grid edge"]))
        for name, value in zip(LAWS[model.kind]["names"], model.params):
            params.append(dict(model=model.name, tau=model.tau, parameter=name, value=value, flags=flags))
        print(model.name, f"tau={model.tau}", dict(zip(LAWS[model.kind]["names"], model.params.tolist())), flags)
    for model in (b1h, b3):
        terms = list(BASE_TERMS)
        for slot in model.groups:
            names = ("inv_gap", "inv_gap_dv", "v2") if slot == "lead" else ("present", "s", "dv")
            terms += [f"{slot}:{name}" for name in names]
        params += [dict(model=model.name, tau=model.tau, parameter=n, value=c, flags="")
                   for n, c in zip(terms, model.coef)]
    pd.DataFrame(params).to_csv(out / "baselines_params.csv", index=False)
    pd.concat([b1_taus, h_taus, b2_taus, b3_taus]).to_csv(out / "baselines_tau.csv", index=False)
    starts, lengths = sim_sample(df, train, n_tracks, seed)
    pd.DataFrame(dict(track=df["track"].to_numpy()[starts], t=df["t"].to_numpy()[starts],
                      rows=lengths)).to_csv(out / "baselines_calibration_segments.csv", index=False)

    sets = [("i-80", "val", df, val), ("i-80", "test", df, test)]
    external = data / "us-101.parquet"
    if external.exists():
        other = load(external)
        sets.append(("us-101", "external", other, metrics.eligible(other)))
    else:
        print(f"{external} not found, external test skipped")

    scores, differences = [], []
    slots = {name: [] for name, _, _ in variants}
    for site, name, table, mask in sets:
        print(f"scoring {site} {name}: {mask.sum()} rows", flush=True)
        score, difference = metrics.evaluate(models, table, mask, n_boot=n_boot, seed=seed)
        results = [(score, scores), (difference, differences)]
        for variant, variant_gram, variant_frequency in variants:
            drop = slot_drops(variant_gram, b3.tau, table, mask, n_boot, seed).join(variant_frequency, on="slot")
            drop.insert(0, "tau", b3.tau)
            results.append((drop, slots[variant]))
        for frame, store in results:
            frame.insert(0, "split", name)
            frame.insert(0, "site", site)
            store.append(frame)
    scores = pd.concat(scores, ignore_index=True)
    scores.to_csv(out / "baselines_metrics.csv", index=False)
    pd.concat(differences, ignore_index=True).to_csv(out / "baselines_differences.csv", index=False)
    print(scores.to_string(index=False))
    for variant, parts in slots.items():
        table = pd.concat(parts, ignore_index=True)
        table.to_csv(out / f"{variant}.csv", index=False)
        print(variant)
        print(table.to_string(index=False))
    return scores


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", default="data/processed")
    parser.add_argument("--out", default="results/tables")
    args = parser.parse_args()
    main(args.data, args.out)
