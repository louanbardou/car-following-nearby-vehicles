"""Does knowing a driver's profile improve the prediction of their acceleration?

    python -m wiw.profiles
"""
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.cluster import KMeans

from wiw import metrics, model as neural
from wiw.common import SLOTS

ROOT = Path(__file__).resolve().parent.parent
CALIBRATION = 20.0  # s used to estimate a profile
GAP = 3.5  # s skipped so that inputs do not overlap the calibration
MIN_EVAL = 50  # rows
TAU = 1.0
RIDGE = (3.0, 10.0, 30.0, 100.0, 300.0, 1000.0)
CLUSTERS = (2, 3, 4, 6)
OWNERS = ("own", "random", "same_traffic")
Z_NAMES = ("time_headway", "closing_speed", "speed", "acc_std", "hard_braking", "bias", "noise")


def basis(f) -> np.ndarray:
    """Terms of the personal correction."""
    v = np.asarray(f["v_lag"], float)
    gap = np.asarray(f["lead_s_lag"], float)
    dv = np.asarray(f["lead_v_lag"], float) - v
    return np.column_stack([np.ones_like(v), (gap - 15) / 10, dv, (v - 7) / 5, np.asarray(f["a_lag"], float)])


def summary(f, residual) -> np.ndarray:
    """Profile vector of one driver, in the order of Z_NAMES."""
    v = f["v_lag"].to_numpy()
    gap = f["lead_s_lag"].to_numpy()
    a = f["a_lag"].to_numpy()
    return np.array([np.median(np.clip(gap / np.maximum(v, 1.0), 0, 10)),
                     np.mean(v - f["lead_v_lag"].to_numpy()), v.mean(), a.std(),
                     np.quantile(a, 0.1), residual.mean(), residual.std()])


class Part:
    """Rows of one split, cut into calibration and evaluation per driver."""

    def __init__(self, df, split, base):
        self.df = df
        rows = metrics.eligible(df) & (df["split"] == split).to_numpy()
        f = metrics.features(df, rows, TAU, SLOTS)
        f["a"] = df["a"].to_numpy(float)[rows]
        f["period"] = df["period"].to_numpy()[rows]
        f["residual"] = f["a"] - base.predict(f)
        since = (f["t"] - f.groupby("track")["t"].transform("min")) / 1000
        cal, ev = since < CALIBRATION, since >= CALIBRATION + GAP
        n_cal = cal.groupby(f["track"]).sum()
        n_ev = ev.groupby(f["track"]).sum()
        tracks = n_cal.index[(n_cal >= 0.8 * CALIBRATION * 10) & (n_ev >= MIN_EVAL)]
        keep = f["track"].isin(tracks)
        self.cal = f[cal & keep]
        self.eval = f[ev & keep].reset_index(drop=True)
        self.rows = np.zeros(len(df), bool)
        self.rows[np.flatnonzero(rows)[(ev & keep).to_numpy()]] = True
        self.tracks = np.sort(tracks.to_numpy())
        groups = dict(tuple(self.cal.groupby("track")))
        self.z = np.array([summary(groups[i], groups[i]["residual"].to_numpy()) for i in self.tracks])
        self.moments = [(basis(groups[i]), groups[i]["residual"].to_numpy()) for i in self.tracks]
        self.row_driver = np.searchsorted(self.tracks, self.eval["track"].to_numpy())
        self.owner = self._owners(groups)

    def _owners(self, groups, seed=0):
        """For each placebo, whose profile each driver receives."""
        n = len(self.tracks)
        order = np.random.default_rng(seed).permutation(n)
        random = np.empty(n, int)
        random[order] = np.roll(order, 1)
        first = [groups[i].iloc[0] for i in self.tracks]
        period = np.array([r["period"] for r in first])
        lane = np.array([r["lane"] for r in first])
        start = np.array([r["t"] for r in first])
        same = np.empty(n, int)
        for i in range(n):
            ok = (period == period[i]) & (lane != lane[i])
            same[i] = np.flatnonzero(ok)[np.argmin(np.abs(start[ok] - start[i]))] if ok.any() else random[i]
        length = self.df.groupby("track")["length"].first().loc[self.tracks].to_numpy()
        near, alike = random.copy(), random.copy()
        for i in range(n):
            ok = (period == period[i]) & (lane == lane[i])
            ok[i] = False
            if ok.any():
                near[i] = alike[i] = np.flatnonzero(ok)[np.argmin(np.abs(start[ok] - start[i]))]
            ok &= np.abs(length - length[i]) <= 0.5
            if ok.any():
                alike[i] = np.flatnonzero(ok)[np.argmin(np.abs(start[ok] - start[i]))]
        return dict(own=np.arange(n), random=random, same_traffic=same, same_lane=near, same_lane_length=alike)


def personal(part, lam, owner) -> np.ndarray:
    """Ridge coefficients per driver on the calibration residuals."""
    k = part.moments[0][0].shape[1]
    beta = np.array([np.linalg.solve(x.T @ x + lam * np.eye(k), x.T @ r) for x, r in part.moments])
    return beta[part.owner[owner]]


def clustered(train, part, k, owner):
    """K-means on train drivers, one correction per group."""
    mean, std = train.z.mean(0), train.z.std(0)
    km = KMeans(k, n_init=10, random_state=0).fit((train.z - mean) / std)
    x = basis(train.eval)
    group = km.labels_[train.row_driver]
    r = train.eval["residual"].to_numpy()
    beta = np.array([np.linalg.solve(x[group == g].T @ x[group == g] + np.eye(x.shape[1]),
                                     x[group == g].T @ r[group == g]) for g in range(k)])
    labels = km.predict((part.z - mean) / std)
    return beta[labels[part.owner[owner]]], km, mean, std


def correction(beta, part) -> np.ndarray:
    return np.sum(basis(part.eval) * beta[part.row_driver], axis=1)


class Personalised:
    """Model M plus a per-driver linear correction, usable by metrics.evaluate."""

    def __init__(self, name, base, tracks, beta):
        self.name, self.base, self.tau, self.slots = name, base, base.tau, base.slots
        self.tracks, self.beta = tracks, beta

    def predict(self, frame):
        i = np.searchsorted(self.tracks, np.asarray(frame["track"]))
        return self.base.predict(frame) + np.sum(basis(frame) * self.beta[i], axis=1)


def main() -> None:
    torch.set_num_threads(2)
    out = ROOT / "results" / "tables"
    base = neural.load(ROOT / "runs" / "model_s0.pt", device="cpu")
    i80 = pd.read_parquet(ROOT / "data" / "processed" / "i-80.parquet")
    us = pd.read_parquet(ROOT / "data" / "processed" / "us-101.parquet")
    parts = {name: Part(df, split, base) for name, df, split in
             (("train", i80, "train"), ("val", i80, "val"), ("test", i80, "test"), ("us-101", us, "external"))}
    for name, p in parts.items():
        print(f"{name}: {len(p.tracks)} drivers, {len(p.eval)} evaluation rows", flush=True)

    # ridge and k chosen on validation with own profiles
    def rmse(part, beta):
        return np.sqrt(np.mean((part.eval["residual"] - correction(beta, part)) ** 2))

    train, val = parts["train"], parts["val"]
    lam = min(RIDGE, key=lambda x: rmse(val, personal(val, x, "own")))
    k = min(CLUSTERS, key=lambda c: rmse(val, clustered(train, val, c, "own")[0]))
    print(f"chosen on validation: ridge {lam:g}, {k} profiles", flush=True)

    scores, diffs = [], []
    for name in ("test", "us-101"):
        part = parts[name]
        errors = {"M, no profile": part.eval["residual"].to_numpy() ** 2}
        for owner in OWNERS:
            for label, beta in (("personal", personal(part, lam, owner)),
                                ("groups", clustered(train, part, k, owner)[0])):
                errors[f"{label}, {owner}"] = (part.eval["residual"].to_numpy() - correction(beta, part)) ** 2
        score, diff = metrics.bootstrap_rmse(errors, part.eval["track"].to_numpy())
        scores.append(score.assign(site=name, metric="accel_1step", n_drivers=len(part.tracks)))
        diffs.append(diff.assign(site=name, metric="accel_1step"))

        models = [base] + [Personalised(f"personal, {o}", base, part.tracks, personal(part, lam, o)) for o in OWNERS]
        base.name = "M, no profile"
        score, diff = metrics.evaluate(models, part.df, part.rows)
        closed = score["metric"] != "accel_1step"
        scores.append(score[closed].assign(site=name, n_drivers=len(part.tracks)))
        diffs.append(diff[diff["metric"] != "accel_1step"].assign(site=name))

    scores, diffs = pd.concat(scores), pd.concat(diffs)
    scores.to_csv(out / "profile_scores.csv", index=False)
    diffs.to_csv(out / "profile_differences.csv", index=False)

    _, km, mean, std = clustered(train, parts["test"], k, "own")
    centers = pd.DataFrame(km.cluster_centers_ * std + mean, columns=Z_NAMES)
    centers["share_train"] = np.bincount(km.labels_, minlength=k) / len(km.labels_)
    centers.to_csv(out / "profile_groups.csv", index=False)
    pd.set_option("display.width", 200)
    print(scores[["site", "metric", "model", "rmse", "lo", "hi", "collision_share"]].to_string(index=False))
    print(centers.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
