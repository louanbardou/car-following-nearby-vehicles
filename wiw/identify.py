"""Identifiability map: when does the link decision of wiw.model come out right?

    python -m wiw.identify sweep --preset quick|full
    python -m wiw.identify train --preset quick|full
    python -m wiw.identify apply
"""
import argparse
import itertools
import multiprocessing as mp
import os
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import brier_score_loss, roc_auc_score
from sklearn.model_selection import GroupKFold, GroupShuffleSplit

from wiw.sim import LINK_SLOTS, SimConfig, simulate

ROOT = Path(__file__).resolve().parents[1]
SWEEP_DIR = ROOT / "runs" / "sweep"
CLF_PATH = ROOT / "runs" / "identify_clf.joblib"
TABLES = ROOT / "results" / "tables"
FIGURES = ROOT / "results" / "figures"

MODEL_SLOTS = ("lead2", "follow", "left_lead", "right_lead", "adj_rear")
HELD_OUT_FORM = "gap"  # never used to train the classifier
TARGET_ACCURACY = 0.9  # on decidable windows, used to pick the cutoff

PRESETS = {
    "quick": dict(excitation=(0.2, 2.5), forms=("linear", "saturating", "gap"), families=("ovfl",),
                  combos=(0, 7), seeds=1, vehicles=16, duration=160.0, windows=(10.0, 20.0),
                  max_rows=20_000, minutes=None),
    "full": dict(excitation=(0.2, 0.6, 1.2, 2.5), forms=("linear", "saturating", "gap"),
                 families=("ovfl", "idm"), combos=(0, 3, 5, 6), seeds=2, vehicles=30, duration=240.0,
                 windows=(5.0, 10.0, 20.0, 40.0), max_rows=100_000, minutes=10.5),
}
NOISE = (0.05, 0.25)  # position noise (m)
LANE_CORR = (0.2, 0.8)  # correlation between lane head speeds
STRENGTH = ((0.1, 0.25), (0.3, 0.5))  # link gain (1/s), the simulator oscillates above this
TAU_FIT = 1.0  # s, model delay, longer than the simulated 0.4 to 0.7 s

FEATURES = ["window_s", "supported", "n", "n_rows", "avail", "n_ids", "std_v", "std_lead_v", "std_a",
            "std_lead_dv", "std_slot_dv", "corr_dv", "mean_v", "mean_gap", "mean_slot_gap",
            "drop", "threshold", "ratio"]


def model_api():
    from wiw import model
    return model


def set_split(table, gap_s=3.0):
    """Time split: 50% train, 15% val, rest test, with short gaps."""
    t = table["t"].to_numpy() / 1000
    end = t.max()
    split = np.full(len(table), "gap", dtype=object)
    split[t < 0.5 * end] = "train"
    split[(t >= 0.5 * end + gap_s) & (t < 0.65 * end)] = "val"
    split[t >= 0.65 * end + gap_s] = "test"
    table["split"] = split
    return table


def jobs(preset):
    """All simulations of a preset, first replicates first, shuffled."""
    p = PRESETS[preset]
    all_combos = list(itertools.product(range(2), range(2), range(2)))
    out = []
    for e, form, family, c, seed in itertools.product(
            p["excitation"], p["forms"], p["families"], p["combos"], range(p["seeds"])):
        noise, corr, strength = all_combos[c]
        condition = f"e{e:g}_{form}_{family}_n{noise}c{corr}k{strength}"
        out.append(dict(
            condition=condition, name=f"{condition}_s{seed}", rep=seed, seed=len(out), excitation=e, form=form,
            family=family, noise=NOISE[noise], lane_corr=LANE_CORR[corr], strength=STRENGTH[strength],
            vehicles=p["vehicles"], duration=p["duration"], windows=p["windows"],
            max_rows=p["max_rows"]))
    order = np.random.default_rng(0).permutation(len(out))
    return sorted((out[i] for i in order), key=lambda job: job["rep"])


def sim_config(job):
    return SimConfig(vehicles=job["vehicles"], duration=job["duration"], excitation=job["excitation"],
                     noise_std=job["noise"], lane_corr=job["lane_corr"], strength=job["strength"],
                     models=(job["family"],), forms=(job["form"],))


def _std(z):
    z = z[np.isfinite(z)]
    return z.std() if len(z) > 1 else np.nan


def _mean(z):
    z = z[np.isfinite(z)]
    return z.mean() if len(z) else np.nan


def _corr(a, b):
    ok = np.isfinite(a) & np.isfinite(b)
    if ok.sum() < 3:
        return np.nan
    a, b = a[ok], b[ok]
    if a.std() < 1e-9 or b.std() < 1e-9:
        return np.nan
    return np.corrcoef(a, b)[0, 1]


def window_features(table, links, window_s):
    """Add observable statistics of each window to the output of link_scores."""
    links = links.reset_index(drop=True)
    if links.empty:
        return links.reindex(columns=list(dict.fromkeys([*links.columns, *FEATURES])))
    names = ["v", "a", "lead_v", "lead_s", "lead_dv"]
    names += [f"{s}_{q}" for s in MODEL_SLOTS for q in ("id", "s", "dv")]
    part = table[table["valid"] & table["track"].isin(links["track"].unique())]
    part = part.sort_values(["track", "t"], kind="stable")
    columns = {c: part[c].to_numpy(float) for c in dict.fromkeys(names)}
    t = part["t"].to_numpy()
    tracks, first = np.unique(part["track"].to_numpy(), return_index=True)
    bounds = dict(zip(tracks, zip(first, np.append(first[1:], len(part)))))

    rows = [None] * len(links)
    for (track, t0, t1), group in links.groupby(["track", "t_start", "t_end"], sort=False):
        lo, hi = bounds.get(track, (0, 0))
        i = lo + np.searchsorted(t[lo:hi], t0, side="left")
        j = lo + np.searchsorted(t[lo:hi], t1, side="right")
        w = {c: z[i:j] for c, z in columns.items()}
        common = dict(n_rows=j - i, std_v=_std(w["v"]), std_a=_std(w["a"]),
                      std_lead_v=_std(w["lead_v"]), std_lead_dv=_std(w["lead_dv"]),
                      mean_v=_mean(w["v"]), mean_gap=_mean(w["lead_s"]))
        for index, slot in zip(group.index, group["slot"]):
            ids = w[f"{slot}_id"]
            there = ids >= 0
            rows[index] = dict(
                common, avail=there.mean() if len(ids) else 0.0, n_ids=len(np.unique(ids[there])),
                std_slot_dv=_std(w[f"{slot}_dv"]), corr_dv=_corr(w[f"{slot}_dv"], w["lead_dv"]),
                mean_slot_gap=_mean(w[f"{slot}_s"]))
    out = pd.concat([links, pd.DataFrame(rows)], axis=1)
    out["window_s"] = window_s
    out["supported"] = out["supported"].astype(bool)
    threshold = out["threshold"].astype(float)
    out["ratio"] = out["drop"].astype(float) / threshold.where(threshold > 0)
    return out


def add_truth(rows, truth):
    """Add truth (link exists) and correct (decision matches it)."""
    linked = truth.set_index("track")["slot"]
    rows["truth"] = rows["track"].map(linked).to_numpy() == rows["slot"].to_numpy()
    rows["correct"] = rows["supported"] == rows["truth"]
    return rows


def run_job(job, device=None, api=None):
    """Simulate, fit and score; one row per window and slot."""
    api = api or model_api()
    start = time.time()
    table, truth = simulate(sim_config(job), job["seed"])
    table = set_split(table)
    fitted = api.fit(table, tau=TAU_FIT, seed=job["seed"], device=device, max_rows=job["max_rows"])
    out = []
    for window_s in job["windows"]:
        links = api.link_scores(fitted, table, window_s=window_s, split="test")
        if len(links):
            out.append(window_features(table, links, window_s))
    if not out:
        raise RuntimeError(f"no scored window for {job['name']}")
    rows = add_truth(pd.concat(out, ignore_index=True), truth)
    for key in ("name", "condition", "seed", "excitation", "form", "family", "noise", "lane_corr"):
        rows[key] = job[key]
    rows["strength"] = float(np.mean(job["strength"]))
    rows["seconds"] = time.time() - start
    return rows


def _save(job, folder, device):
    rows = run_job(job, device)
    tmp = folder / f"{job['name']}.tmp"
    rows.to_parquet(tmp, index=False)
    tmp.replace(folder / f"{job['name']}.parquet")
    return job["name"], rows["seconds"].iloc[0], None


def _worker(args):
    try:
        return _save(*args)
    except Exception as error:  # keep the sweep going, the config is retried next time
        return args[0]["name"], 0.0, repr(error)


def _init_worker():
    import torch
    torch.set_num_threads(1)


def sweep(preset, workers, device, minutes=None):
    """Run the missing configs; running again resumes."""
    folder = SWEEP_DIR / preset
    folder.mkdir(parents=True, exist_ok=True)
    todo = [j for j in jobs(preset) if not (folder / f"{j['name']}.parquet").exists()]
    minutes = PRESETS[preset]["minutes"] if minutes is None else minutes
    print(f"{len(todo)} of {len(jobs(preset))} configs to run, {workers} workers, device {device}", flush=True)
    if not todo:
        return
    for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[name] = "1"
    start = time.time()
    done = failed = 0
    pool = mp.get_context("spawn").Pool(workers, initializer=_init_worker)
    try:
        results = pool.imap_unordered(_worker, [(j, folder, device) for j in todo])
        for _ in todo:
            left = None if not minutes else max(minutes * 60 - (time.time() - start), 0.1)
            try:
                name, seconds, error = results.next(timeout=left)
            except mp.TimeoutError:
                print(f"time limit of {minutes:g} min reached", flush=True)
                break
            done += error is None
            failed += error is not None
            status = f"{seconds:.0f} s" if error is None else f"FAILED {error}"
            print(f"[{done + failed}/{len(todo)}] {name}: {status}", flush=True)
    finally:
        pool.terminate()
        pool.join()
    print(f"{done} done, {failed} failed, {(time.time() - start) / 60:.1f} min")


def load_sweep(preset):
    files = sorted((SWEEP_DIR / preset).glob("*.parquet"))
    if not files:
        raise SystemExit(f"no sweep results in {SWEEP_DIR / preset}")
    return pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)


def recovery_map(rows):
    """Precision, recall and F1 by excitation and window duration."""
    out = []
    for (e, w), g in rows[rows["slot"].isin(LINK_SLOTS)].groupby(["excitation", "window_s"]):
        s, y = g["supported"].to_numpy(bool), g["truth"].to_numpy(bool)
        tp, fp, fn = (s & y).sum(), (s & ~y).sum(), (~s & y).sum()
        p, q = y.mean(), s.mean()
        out.append(dict(
            excitation=e, window_s=w, configs=g["name"].nunique(), n=len(g), tp=tp, fp=fp, fn=fn,
            precision=tp / (tp + fp) if tp + fp else np.nan,
            recall=tp / (tp + fn) if tp + fn else np.nan,
            f1=2 * tp / (2 * tp + fp + fn) if tp + fp + fn else np.nan,
            f1_chance=2 * p * q / (p + q) if p + q else np.nan,  # random decisions at the same rate
            false_positive_rate=fp / (~y).sum() if (~y).any() else np.nan))
    return pd.DataFrame(out)


def plot_map(table, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
    chance = table.assign(gain=table["f1"] - table["f1_chance"])
    panels = [("f1", "F1 of supported links", "Blues", 0, None),
              ("gain", "F1 minus F1 of random decisions", "RdBu", None, None)]
    for ax, (column, title, cmap, low, high) in zip(axes, panels):
        grid = chance.pivot(index="excitation", columns="window_s", values=column)
        top = np.nanmax(np.abs(grid.to_numpy())) if np.isfinite(grid.to_numpy()).any() else 1.0
        top = max(top, 0.05)
        lo, hi = (0, top) if low == 0 else (-top, top)
        image = ax.imshow(grid, origin="lower", aspect="auto", cmap=cmap, vmin=lo, vmax=hi)
        for (i, j), value in np.ndenumerate(grid.to_numpy()):
            if np.isfinite(value):
                dark = abs(value) > 0.6 * top
                ax.text(j, i, f"{value:.2f}", ha="center", va="center", color="white" if dark else "black")
        ax.set_xticks(range(len(grid.columns)), [f"{w:g}" for w in grid.columns])
        ax.set_yticks(range(len(grid.index)), [f"{e:g}" for e in grid.index])
        ax.set_xlabel("window duration (s)")
        ax.set_ylabel("excitation: std of head speed (m/s)")
        ax.set_title(title)
        fig.colorbar(image, ax=ax)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def _classifier():
    return HistGradientBoostingClassifier(learning_rate=0.05, max_iter=200, max_leaf_nodes=15,
                                          min_samples_leaf=100, l2_regularization=1.0,
                                          early_stopping=False, random_state=0)


def _matrix(rows, features=FEATURES):
    return rows[features].to_numpy(float)


def _prob(clf, rows, features=FEATURES):
    return clf.predict_proba(_matrix(rows, features))[:, list(clf.classes_).index(True)]


def choose_cutoff(p, correct, target=TARGET_ACCURACY):
    """Smallest cutoff reaching the target accuracy, else 0.99."""
    for cutoff in np.arange(50, 100) / 100:
        keep = p >= cutoff
        if keep.any() and correct[keep].mean() >= target:
            return float(cutoff)
    return 0.99


def evaluate(rows, p, p_ratio, majority, cutoff):
    y = rows["correct"].to_numpy(bool)
    s = rows["supported"].to_numpy(bool)
    keep = p >= cutoff
    both = 0 < y.sum() < len(y)

    def mean(z):
        return z.mean() if len(z) else np.nan

    return dict(
        n=len(y), configs=rows["name"].nunique(), share_correct=y.mean(),
        accuracy=mean((p >= 0.5) == y), accuracy_trivial=mean(y == majority),
        accuracy_ratio_only=mean((p_ratio >= 0.5) == y),
        auc=roc_auc_score(y, p) if both else np.nan,
        auc_ratio_only=roc_auc_score(y, p_ratio) if both else np.nan,
        brier=brier_score_loss(y, p), brier_trivial=np.mean((y - rows.attrs["base_rate"]) ** 2),
        cutoff=cutoff, decidable=keep.mean(), accuracy_decidable=mean(y[keep]),
        n_supported=s.sum(), decidable_supported=mean(keep[s]), accuracy_supported=mean(y[s]),
        accuracy_supported_decidable=mean(y[s & keep]),
        n_not_supported=(~s).sum(), decidable_not_supported=mean(keep[~s]),
        accuracy_not_supported_decidable=mean(y[~s & keep]))


def calibration(rows, p, bins=10):
    index = np.minimum((p * bins).astype(int), bins - 1)
    y = rows["correct"].to_numpy(float)
    return pd.DataFrame([dict(bin_low=b / bins, bin_high=(b + 1) / bins, n=(index == b).sum(),
                              mean_p=p[index == b].mean(), share_correct=y[index == b].mean())
                         for b in np.unique(index)])


def train_classifier(rows):
    """Train on some configs, test on other configs and on the held-out link form."""
    sim_rows = rows
    # the simulator never links follow or adj_rear
    rows = rows[rows["slot"].isin(LINK_SLOTS)].reset_index(drop=True)
    new_form = rows[rows["form"] == HELD_OUT_FORM]
    seen = rows[rows["form"] != HELD_OUT_FORM]
    split = GroupShuffleSplit(n_splits=1, test_size=0.25, random_state=0)
    i, j = next(split.split(seen, groups=seen["condition"]))
    train, test = seen.iloc[i], seen.iloc[j]
    y = train["correct"].to_numpy(bool)
    if y.all() or not y.any():
        raise SystemExit("all training decisions have the same outcome, nothing to learn")

    # cutoff from out-of-fold predictions
    folds = GroupKFold(min(5, train["condition"].nunique()))
    oof = np.full(len(train), np.nan)
    for a, b in folds.split(train, groups=train["condition"]):
        oof[b] = _prob(_classifier().fit(_matrix(train.iloc[a]), y[a]), train.iloc[b])
    cutoff = choose_cutoff(oof, y)

    small = ["ratio", "supported"]
    clf = _classifier().fit(_matrix(train), y)
    ratio_clf = _classifier().fit(_matrix(train, small), y)
    majority = y.mean() >= 0.5

    other = sim_rows[~sim_rows["slot"].isin(LINK_SLOTS) & sim_rows["condition"].isin(test["condition"])]
    sets = {"train_out_of_fold": train, "held_out_configs": test, "held_out_form": new_form,
            "never_linked_slots": other}
    scores, bins = [], []
    for name, part in sets.items():
        if not len(part):
            continue
        part = part.copy()
        part.attrs["base_rate"] = y.mean()
        p = oof if name == "train_out_of_fold" else _prob(clf, part)
        p_ratio = _prob(ratio_clf, part, small)
        scores.append(dict(set=name, **evaluate(part, p, p_ratio, majority, cutoff)))
        bins.append(calibration(part, p).assign(set=name))
    saved = dict(clf=clf, features=FEATURES, cutoff=cutoff)
    return saved, pd.DataFrame(scores), pd.concat(bins, ignore_index=True)


def train(preset):
    rows = load_sweep(preset)
    TABLES.mkdir(parents=True, exist_ok=True)
    table = recovery_map(rows)
    table.to_csv(TABLES / "identifiability_map.csv", index=False)
    plot_map(table, FIGURES / "identifiability_map.png")
    saved, scores, bins = train_classifier(rows)
    saved["preset"] = preset
    CLF_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(saved, CLF_PATH)
    scores.to_csv(TABLES / "classifier_scores.csv", index=False)
    bins.to_csv(TABLES / "classifier_calibration.csv", index=False)
    print(f"{rows['name'].nunique()} configs, median {rows.groupby('name')['seconds'].first().median():.0f} s each")
    print(table.round(3).to_string(index=False))
    print(scores.set_index("set").T.to_string())


def add_status(rows, saved):
    """Add p_ok and status; below the cutoff a window is undecidable."""
    rows = rows.copy()
    rows["p_ok"] = _prob(saved["clf"], rows, saved["features"])
    decision = np.where(rows["supported"], "supported", "not_supported")
    rows["status"] = np.where(rows["p_ok"] >= saved["cutoff"], decision, "undecidable")
    return rows


def score_table(api, fitted, table, saved, window_s, split="test"):
    links = api.link_scores(fitted, table, window_s=window_s, split=split)
    if not len(links):
        raise SystemExit("link_scores returned no window")
    return add_status(window_features(table, links, window_s), saved)


def saved_model(api, path, device):
    """Load the saved model, None if the default file is absent."""
    saved = Path(path) if path else ROOT / "runs" / "model_s0.pt"
    if saved.exists():
        print(f"model loaded from {saved}")
        return api.load(saved, device=device)
    if path:
        raise SystemExit(f"missing {saved}")
    return None


def apply(data, model_path, device, window_s, max_rows, api=None):
    api = api or model_api()
    if not CLF_PATH.exists():
        raise SystemExit("run the train step first")
    saved = joblib.load(CLF_PATH)
    TABLES.mkdir(parents=True, exist_ok=True)
    (ROOT / "runs").mkdir(exist_ok=True)
    print(f"classifier from preset {saved.get('preset')}, cutoff {saved['cutoff']}")
    real = saved_model(api, model_path, device)
    tau = TAU_FIT if real is None else real.tau
    if tau != TAU_FIT:
        print(f"warning: model delay {tau} s, the classifier was trained with {TAU_FIT} s")

    examples = []
    for label, excitation in (("low", 0.2), ("high", 2.5)):
        table, truth = simulate(SimConfig(excitation=excitation), seed=1000)
        table = set_split(table)
        table.to_parquet(ROOT / "runs" / f"sim_example_{label}.parquet", index=False)
        fitted = api.fit(table, tau=tau, seed=0, device=device, max_rows=PRESETS["full"]["max_rows"])
        rows = add_truth(score_table(api, fitted, table, saved, window_s), truth)
        examples.append(rows.assign(excitation=label))
    columns = ["excitation", "track", "t_start", "t_end", "slot", "status", "truth"]
    pd.concat(examples, ignore_index=True)[columns].to_parquet(TABLES / "sim_links.parquet", index=False)
    print(f"wrote {TABLES / 'sim_links.parquet'}")

    if not Path(data).exists():
        raise SystemExit(f"missing {data}")
    table = pd.read_parquet(data)
    if real is None:
        print("no saved model, fitting one")
        real = api.fit(table, tau=tau, device=device, max_rows=max_rows)
    rows = score_table(api, real, table, saved, window_s)
    columns = ["track", "t_start", "t_end", "slot", "drop", "threshold", "p_ok", "status"]
    rows[columns].to_parquet(TABLES / "links_i80.parquet", index=False)
    print(f"wrote {TABLES / 'links_i80.parquet'}, {len(rows)} rows")
    print(rows.groupby("slot")["status"].value_counts(normalize=True).round(3).to_string())


def default_device():
    import torch
    return "cuda" if torch.cuda.is_available() else "cpu"


def main(argv=None):
    parser = argparse.ArgumentParser(prog="python -m wiw.identify")
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("sweep")
    p.add_argument("--preset", choices=PRESETS, default="quick")
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--device", default=None)
    p.add_argument("--minutes", type=float, default=None, help="time limit, 0 for none")
    p = sub.add_parser("train")
    p.add_argument("--preset", choices=PRESETS, default="full")
    p = sub.add_parser("apply")
    p.add_argument("--data", default=str(ROOT / "data" / "processed" / "i-80.parquet"))
    p.add_argument("--model", default=None, help="saved model, default runs/model_s0.pt, fitted if absent")
    p.add_argument("--device", default=None)
    p.add_argument("--window", type=float, default=20.0)
    p.add_argument("--max-rows", type=int, default=None)
    args = parser.parse_args(argv)
    if args.command == "sweep":
        sweep(args.preset, args.workers, args.device or default_device(), args.minutes)
    elif args.command == "train":
        train(args.preset)
    else:
        apply(args.data, args.model, args.device or default_device(), args.window, args.max_rows)


if __name__ == "__main__":
    main()
