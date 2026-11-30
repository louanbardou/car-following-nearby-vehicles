"""Does a driver's own preferred distance improve closed-loop prediction?

    python -m wiw.headway
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.optimize import least_squares

from wiw import metrics
from wiw.profiles import CALIBRATION, GAP, Part

ROOT = Path(__file__).resolve().parent.parent
TAU = 1.0
WINDOWS = (10, 20, 30)  # s, closed-loop horizons
WEIGHTS = (0.25, 0.5, 0.75, 1.0)
FIT_WINDOWS = 600
OWNERS = ("own", "random", "same_traffic", "same_lane", "same_lane_length")
START = np.array([0.05, 0.4, 3.0, 1.8])  # k1, k2, eta, th
BOUNDS = ([0.001, 0.0, 0.0, 0.0], [1.0, 2.0, 40.0, 5.0])


class Zero:
    """Dummy base model, profiles.Part needs one for residuals."""

    def predict(self, frame):
        return np.zeros(len(frame["v_lag"]))


def law(p, offset, f):
    k1, k2, eta, th = p
    v = f["v_lag"]
    return k1 * (f["lead_s_lag"] - eta - th * v - offset) + k2 * (f["lead_v_lag"] - v)


class Follower:
    name, tau, slots = "follower", TAU, ("lead",)

    def __init__(self, name, params, tracks, offsets):
        self.name, self.params, self.tracks, self.offsets = name, params, tracks, offsets

    def predict(self, frame):
        i = np.searchsorted(self.tracks, np.asarray(frame["track"]))
        f = {c: np.asarray(frame[c], float) for c in ("v_lag", "lead_s_lag", "lead_v_lag")}
        return law(self.params, self.offsets[i], f)


def offsets(part, params, weight, owner) -> np.ndarray:
    """weight * median gap error of each driver during calibration."""
    _, _, eta, th = params
    c = part.cal
    excess = c["lead_s_lag"] - eta - th * c["v_lag"]
    own = excess.groupby(c["track"]).median().loc[part.tracks].to_numpy()
    return weight * own[part.owner[owner]]


def fit(part, weight, seconds=20, seed=0) -> np.ndarray:
    """Fit k1, k2, eta, th on closed-loop errors of train drivers."""
    steps = seconds * 10
    starts, lengths = metrics.segments(part.df, part.rows, steps, steps)
    pick = np.random.default_rng(seed).choice(len(starts), min(FIT_WINDOWS, len(starts)), replace=False)
    starts, lengths = starts[pick], lengths[pick]
    windows = metrics.prepare_windows(part.df, starts, lengths, TAU, ("lead",))
    driver = np.searchsorted(part.tracks, part.df["track"].to_numpy()[starts])

    def residual(p):
        shift = offsets(part, p, weight, "own")[driver]
        x, v = metrics.simulate(lambda f: law(p, shift, f), windows)
        return np.concatenate([((windows["x"] - x) / 3.0).ravel(), (v - windows["v"]).ravel()])

    return least_squares(residual, START, bounds=BOUNDS, max_nfev=60, diff_step=1e-4).x


def new_leader(part, starts) -> np.ndarray:
    """True where the leader was never ahead of the driver up to the end of calibration."""
    end = part.cal.groupby("track")["t"].min() + CALIBRATION * 1000
    d = part.df[part.df["track"].isin(part.tracks)]
    seen = d[d["t"] < d["track"].map(end)].groupby("track")["lead_id"].agg(set).to_dict()
    lead, track = part.df["lead_id"].to_numpy(), part.df["track"].to_numpy()
    return np.array([lead[s] not in seen[track[s]] for s in starts])


def evaluate(models, part, seconds, n_boot=1000, only_new_leader=False):
    steps = seconds * 10
    starts, lengths = metrics.segments(part.df, part.rows, steps, steps)
    if only_new_leader:
        keep = new_leader(part, starts)
        starts, lengths = starts[keep], lengths[keep]
    gap, speed, crash = {}, {}, {}
    for m in models:
        run = metrics.rollout(m, part.df, starts, lengths)
        gap[m.name] = (run["gap_error"] ** 2).sum(axis=1)
        speed[m.name] = (run["speed_error"] ** 2).sum(axis=1)
        crash[m.name] = run["collision"].mean()
        counts, tracks = run["mask"].sum(axis=1), run["track"]
    out = []
    for metric, errors in (("gap", gap), ("speed", speed)):
        score, diff = metrics.bootstrap_rmse(errors, tracks, counts=counts, n_boot=n_boot)
        out.append((score.assign(metric=metric, horizon_s=seconds, n_windows=len(starts)),
                    diff.assign(metric=metric, horizon_s=seconds)))
    score = pd.concat([s for s, _ in out])
    score["collision_share"] = score["model"].map(crash)
    return score, pd.concat([d for _, d in out])


def main() -> None:
    tables = ROOT / "results" / "tables"
    i80 = pd.read_parquet(ROOT / "data" / "processed" / "i-80.parquet")
    us = pd.read_parquet(ROOT / "data" / "processed" / "us-101.parquet")
    parts = {name: Part(df, split, Zero()) for name, df, split in
             (("train", i80, "train"), ("val", i80, "val"), ("test", i80, "test"), ("us-101", us, "external"))}
    print(f"calibration {CALIBRATION:g} s, gap {GAP:g} s")
    for name, p in parts.items():
        print(f"{name}: {len(p.tracks)} drivers", flush=True)

    shared = fit(parts["train"], 0.0)
    candidates = {w: fit(parts["train"], w) for w in WEIGHTS}

    def validation_error(w):
        p = parts["val"]
        m = Follower("m", candidates[w], p.tracks, offsets(p, candidates[w], w, "own"))
        score, _ = evaluate([m], p, 20, n_boot=10)
        return score.loc[score["metric"] == "gap", "rmse"].iloc[0]

    errors = {w: validation_error(w) for w in WEIGHTS}
    weight = min(errors, key=errors.get)
    params = candidates[weight]
    print("validation gap error by weight:", {w: round(e, 3) for w, e in errors.items()})
    print("shared law  k1, k2, eta, th:", shared.round(3))
    print(f"with offset k1, k2, eta, th: {params.round(3)}, weight {weight}", flush=True)

    scores, diffs = [], []
    for name in ("test", "us-101"):
        p = parts[name]
        models = [Follower("shared law", shared, p.tracks, np.zeros(len(p.tracks)))]
        models += [Follower("offset, none", params, p.tracks, np.zeros(len(p.tracks)))]
        models += [Follower(f"offset, {o}", params, p.tracks, offsets(p, params, weight, o)) for o in OWNERS]
        for seconds in WINDOWS:
            for new in (False, True):
                score, diff = evaluate(models, p, seconds, only_new_leader=new)
                subset = "new leader" if new else "all"
                scores.append(score.assign(site=name, windows=subset))
                diffs.append(diff.assign(site=name, windows=subset))
    scores, diffs = pd.concat(scores), pd.concat(diffs)
    scores.to_csv(tables / "headway_scores.csv", index=False)
    diffs.to_csv(tables / "headway_differences.csv", index=False)
    pd.DataFrame([shared, params], columns=["k1", "k2", "eta", "th"],
                 index=["shared", "with offset"]).assign(weight=[0, weight]).to_csv(tables / "headway_params.csv")
    print(scores[["site", "windows", "horizon_s", "metric", "model", "rmse", "lo", "hi", "n_windows",
                  "collision_share"]].to_string(index=False))
    plot(scores)


def plot(scores) -> None:
    styles = {"shared law": ("#999999", "-", "law fitted for everyone"),
              "offset, none": ("#000000", "-.", "same settings, no personal distance"),
              "offset, own": ("#0072B2", "-", "driver's own distance"),
              "offset, same_lane": ("#CC79A7", ":", "distance of another driver, same lane")}
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2))
    for ax, (site, title) in zip(axes, (("test", "I-80, later period"), ("us-101", "US-101, other site"))):
        d = scores[(scores["site"] == site) & (scores["metric"] == "gap") & (scores["windows"] == "all")]
        for model, (color, line, label) in styles.items():
            m = d[d["model"] == model].sort_values("horizon_s")
            ax.plot(m["horizon_s"], m["rmse"], color=color, ls=line, marker="o", label=label)
        ax.set_title(title)
        ax.set_xlabel("simulated horizon (s)")
        ax.set_xticks(list(WINDOWS))
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("distance error (m), lower is better")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncols=2, frameon=False, fontsize=9)
    fig.tight_layout(rect=(0, 0.12, 1, 1))
    fig.savefig(ROOT / "results" / "figures" / "driver_distance.png", dpi=160)


if __name__ == "__main__":
    main()
