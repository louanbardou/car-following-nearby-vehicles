"""Model M: a frozen linear law plus one small network per neighbor slot, and the link test.

    python -m wiw.model [--taus 1.0 1.2 1.5] [--lams 1e-4 1e-3 1e-2] [--seeds 3] [--device cuda]

a(t) = linear law + ego network + sum over slots of h_j(dv, gap, ego v), all inputs taken at t - tau
"""
import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn

from wiw import baselines, decoys, metrics
from wiw.common import DT, HISTORY, SLOTS

ALL_SLOTS = SLOTS + decoys.DECOYS
TESTED = tuple(s for s in SLOTS if s != "lead")
SENTINEL = "follow"
WIDTH = 32
EPOCHS = 60
BATCH = 4096
LR = 3e-3
PATIENCE = 8
CHUNK = 200_000     # rows per forward pass outside training
LEVEL = 0.95        # decoy quantile used as threshold


def default_device(device=None) -> str:
    return device or ("cuda" if torch.cuda.is_available() else "cpu")


def design(table: pd.DataFrame, tau: float, split=None) -> pd.DataFrame:
    """Delayed features of all slots on eligible rows (same rows with or without ego history)."""
    df = table.sort_values(["track", "t"], kind="stable").reset_index(drop=True)
    df = decoys.add_hard(df)
    rows = metrics.eligible(df)
    frame = metrics.features(df, rows, tau, SLOTS + decoys.HARD)
    labels = df["split"].to_numpy()[rows]
    frame = decoys.add_easy(frame, labels)
    frame["a"] = df["a"].to_numpy(float)[rows]
    frame["split"] = labels
    if split is not None:
        frame = frame[labels == split].reset_index(drop=True)
    if len(frame) == 0:
        raise ValueError(f"no eligible row (split={split})")
    return frame


def inputs(frame, slots):
    """Network inputs (rows, slots, 3) and mask of usable slots (rows, slots)."""
    v_lag = np.asarray(frame["v_lag"], np.float32)
    x = np.empty((len(v_lag), len(slots), 3), np.float32)
    ok = np.empty((len(v_lag), len(slots)), bool)
    for j, slot in enumerate(slots):
        x[:, j, 0] = frame[f"{slot}_dv_lag"]
        x[:, j, 1] = frame[f"{slot}_s_lag"]
        x[:, j, 2] = v_lag
        ok[:, j] = np.asarray(frame[f"{slot}_ok"], bool) & np.isfinite(x[:, j]).all(axis=1)
    x[~ok] = 0.0
    return x, ok


def ego_inputs(frame, ego_history):
    """Ego network inputs (a_lag, v_lag, 0), shape (rows, 1, 3), and mask."""
    v = np.asarray(frame["v_lag"], np.float32)
    x = np.zeros((len(v), 1, 3), np.float32)
    ok = np.zeros((len(v), 1), bool)
    if ego_history:
        x[:, 0, 0] = frame["a_lag"]
        x[:, 0, 1] = v
        ok[:, 0] = np.isfinite(x[:, 0]).all(axis=1)
        x[~ok] = 0.0
    return x, ok


def linear_terms(frame) -> np.ndarray:
    """Columns of the linear law, all lagged."""
    v = np.asarray(frame["v_lag"], float)
    columns = [np.ones_like(v), np.asarray(frame["lead_s_lag"], float), v,
               np.asarray(frame["lead_v_lag"], float) - v]
    columns += [np.asarray(frame[name], float) for name in ("a_lag",) + HISTORY]
    return np.column_stack(columns)


def physics(params, frame, ego_history) -> np.ndarray:
    """Linear law, 0 where an input is missing."""
    if ego_history:
        a = linear_terms(frame) @ params
    else:
        a = baselines.ovrv(params, np.asarray(frame["v_lag"], float),
                           np.asarray(frame["lead_s_lag"], float), np.asarray(frame["lead_v_lag"], float))
    return np.where(np.isfinite(a), a, 0.0)


def fit_physics(frame, ego_history) -> np.ndarray:
    """Fit the linear law: free least squares with ego history, bounded OVRV without."""
    a = frame["a"].to_numpy(float)
    if ego_history:
        x = linear_terms(frame)
    else:
        x = frame[["v_lag", "lead_s_lag", "lead_v_lag"]].to_numpy(float)
    ok = np.isfinite(x).all(axis=1) & np.isfinite(a)
    if not ego_history:
        return baselines.fit_ovrv_linear(*x[ok].T, a[ok])
    scale = np.sqrt((x[ok] ** 2).mean(axis=0))
    scale[scale == 0] = 1.0
    return np.linalg.lstsq(x[ok] / scale, a[ok], rcond=1e-10)[0] / scale


class SlotNets(nn.Module):
    """One 3-32-32-1 tanh network per slot, evaluated together."""

    def __init__(self, n_slots, width=WIDTH):
        super().__init__()

        def uniform(*shape, scale):
            return nn.Parameter((2 * torch.rand(*shape) - 1) * scale)

        self.w1 = uniform(n_slots, 3, width, scale=3 ** -0.5)
        self.b1 = uniform(n_slots, 1, width, scale=3 ** -0.5)
        self.w2 = uniform(n_slots, width, width, scale=width ** -0.5)
        self.b2 = uniform(n_slots, 1, width, scale=width ** -0.5)
        self.w3 = nn.Parameter(torch.zeros(n_slots, width, 1))  # contributions start at zero
        self.b3 = nn.Parameter(torch.zeros(n_slots, 1, 1))

    def forward(self, x, ok):
        z = x.transpose(0, 1)
        z = torch.tanh(z @ self.w1 + self.b1)
        z = torch.tanh(z @ self.w2 + self.b2)
        return (z @ self.w3 + self.b3)[..., 0].T * ok


class Joint(nn.Module):
    """Base networks followed by the other slots."""

    def __init__(self, base, other):
        super().__init__()
        self.base, self.other = base, other

    def forward(self, x, ok):
        return torch.cat([self.base(x[:, :2], ok[:, :2]), self.other(x[:, 2:], ok[:, 2:])], dim=1)


def train_nets(nets, train, val, lam, epochs, batch, seed, free=0):
    """Adam on MSE + lam * sum_j sqrt(mean h_j^2), early stopping on validation MSE.

    The first `free` networks are not penalized.
    """
    x, ok, target = train
    n = len(target)
    batch = min(batch, max(256, n // 50))
    optimizer = torch.optim.Adam(nets.parameters(), lr=LR)
    generator = torch.Generator().manual_seed(seed)

    def val_mse():
        with torch.no_grad():
            total = 0.0
            for i in range(0, len(val[2]), CHUNK):
                h = nets(val[0][i:i + CHUNK], val[1][i:i + CHUNK])
                total += ((h.sum(1) - val[2][i:i + CHUNK]) ** 2).sum().item()
        return total / len(val[2])

    best, state, wait = val_mse(), {k: v.clone() for k, v in nets.state_dict().items()}, 0
    for epoch in range(epochs):
        order = torch.randperm(n, generator=generator).to(target.device)
        for i in range(0, n, batch):
            idx = order[i:i + batch]
            h = nets(x[idx], ok[idx])
            loss = ((h.sum(1) - target[idx]) ** 2).mean() + lam * (h[:, free:].pow(2).mean(0) + 1e-8).sqrt().sum()
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        value = val_mse()
        if value < best - 1e-5:
            best, wait = value, 0
            state = {k: v.clone() for k, v in nets.state_dict().items()}
        else:
            wait += 1
            if wait >= PATIENCE:
                break
    nets.load_state_dict(state)
    return best, epoch + 1


class Model:
    """Fitted model M. predict() sets the decoys to their mean."""

    def __init__(self, tau, lam, seed, ego_history, params, mean, std, device, name="M"):
        self.name, self.tau, self.lam, self.seed = name, tau, lam, seed
        self.ego_history = ego_history
        self.slots = SLOTS
        self.params = np.asarray(params, float)
        # one scaling row per slot, ego network last
        self.mean, self.std = np.asarray(mean, np.float32), np.asarray(std, np.float32)
        self.device = device
        self.base_net = SlotNets(2).to(device)                    # leader, ego
        self.other_net = SlotNets(len(ALL_SLOTS) - 1).to(device)
        self.slot_mean = np.zeros(len(ALL_SLOTS))   # mean contribution over usable training rows
        self.ok_share = np.zeros(len(ALL_SLOTS))
        self.val_mse = np.nan

    def arrays(self, frame, slots=ALL_SLOTS):
        """Standardized inputs and masks for the base (leader, ego) and the other slots."""
        n = len(frame["v_lag"])
        x = np.zeros((n, len(ALL_SLOTS) + 1, 3), np.float32)
        ok = np.zeros((n, len(ALL_SLOTS) + 1), bool)
        columns = [ALL_SLOTS.index(s) for s in slots]
        x[:, columns], ok[:, columns] = inputs(frame, slots)
        if 0 in columns and "a_lag" in frame:
            x[:, -1:], ok[:, -1:] = ego_inputs(frame, self.ego_history)
        x = (x - self.mean) / self.std
        x[~ok] = 0.0
        base = [0, len(ALL_SLOTS)]
        return x[:, base], ok[:, base], x[:, 1:-1], ok[:, 1:-1]

    def outputs(self, frame, slots=ALL_SLOTS):
        """Slot outputs h (rows, all slots), ego output and slot masks."""
        base_x, base_ok, x, ok = self.arrays(frame, slots)
        h = np.zeros((len(ok), len(ALL_SLOTS)))
        ego = np.zeros(len(ok))
        with torch.no_grad():
            for i in range(0, len(ok), CHUNK):
                part = slice(i, i + CHUNK)
                b = self.base_net(self.tensor(base_x[part]), self.tensor(base_ok[part])).cpu().numpy()
                h[part, 0], ego[part] = b[:, 0], b[:, 1]
                h[part, 1:] = self.other_net(self.tensor(x[part]), self.tensor(ok[part])).cpu().numpy()
        return h, ego, np.column_stack([base_ok[:, 0], ok])

    def tensor(self, array):
        return torch.from_numpy(np.ascontiguousarray(array)).to(self.device)

    def contributions(self, frame, slots=ALL_SLOTS):
        """h_j in m/s^2 (0 where the slot is not usable) and the mask."""
        h, _, ok = self.outputs(frame, slots)
        columns = [ALL_SLOTS.index(s) for s in slots]
        return h[:, columns], ok[:, columns]

    def predict(self, frame):
        h, ego, _ = self.outputs(frame, SLOTS)
        n_real = len(SLOTS)
        offset = (self.slot_mean[n_real:] * self.ok_share[n_real:]).sum()
        return physics(self.params, frame, self.ego_history) + ego + h[:, :n_real].sum(axis=1) + offset

    def error(self, frame):
        """Error with all slots, decoys included, plus h and masks."""
        h, ego, ok = self.outputs(frame)
        return physics(self.params, frame, self.ego_history) + ego + h.sum(axis=1) - np.asarray(frame["a"], float), h, ok

    def save(self, path):
        torch.save(dict(name=self.name, tau=self.tau, lam=self.lam, seed=self.seed,
                        ego_history=self.ego_history,
                        params=self.params.tolist(), mean=self.mean.tolist(), std=self.std.tolist(),
                        slot_mean=self.slot_mean.tolist(), ok_share=self.ok_share.tolist(),
                        val_mse=float(self.val_mse), slots=list(ALL_SLOTS),
                        base_net=self.base_net.state_dict(), other_net=self.other_net.state_dict()), path)


def load(path, device=None) -> Model:
    device = default_device(device)
    s = torch.load(path, map_location=device, weights_only=True)
    if tuple(s["slots"]) != ALL_SLOTS:
        raise ValueError("saved model uses other slots")
    model = Model(s["tau"], s["lam"], s["seed"], s["ego_history"], s["params"], s["mean"], s["std"],
                  device, s["name"])
    model.base_net.load_state_dict(s["base_net"])
    model.other_net.load_state_dict(s["other_net"])
    model.slot_mean, model.ok_share = np.array(s["slot_mean"]), np.array(s["ok_share"])
    model.val_mse = s["val_mse"]
    return model


def fit_design(frame, tau, lam=1e-3, seed=0, device=None, max_rows=None, ego_history=True,
               epochs=EPOCHS, batch=BATCH):
    """Fit model M from the output of design(table, tau)."""
    device = default_device(device)
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    parts = {}
    for name in ("train", "val"):
        rows = np.flatnonzero(frame["split"].to_numpy() == name)
        if len(rows) == 0:
            raise ValueError(f"no eligible row in split {name}")
        parts[name] = rows
    params = fit_physics(frame.iloc[parts["train"]], ego_history)
    if max_rows:
        parts = {k: np.sort(rng.choice(r, min(max_rows, len(r)), replace=False)) for k, r in parts.items()}

    train = frame.iloc[parts["train"]]
    x, ok = inputs(train, ALL_SLOTS)
    ego_x, ego_ok = ego_inputs(train, ego_history)
    x, ok = np.concatenate([x, ego_x], axis=1), np.concatenate([ok, ego_ok], axis=1)
    mean, std = np.zeros((x.shape[1], 3)), np.ones((x.shape[1], 3))
    for j in range(x.shape[1]):
        if ok[:, j].sum() > 1:
            mean[j] = x[ok[:, j], j].mean(axis=0, dtype=float)
            std[j] = x[ok[:, j], j].std(axis=0, dtype=float)
    std[std < 1e-6] = 1.0

    model = Model(tau, lam, seed, ego_history, params, mean, std, device)
    data = {}
    for name, rows in parts.items():
        part = frame.iloc[rows]
        base_x, base_ok, other_x, other_ok = model.arrays(part)
        residual = (part["a"].to_numpy(float) - physics(params, part, ego_history)).astype(np.float32)
        data[name] = tuple(model.tensor(q) for q in (np.concatenate([base_x, other_x], axis=1),
                                                     np.concatenate([base_ok, other_ok], axis=1), residual))

    # leader and ego networks first, no penalty
    base = {name: (x[:, :2], ok[:, :2], residual) for name, (x, ok, residual) in data.items()}
    train_nets(model.base_net, base["train"], base["val"], 0.0, epochs, batch, seed)
    # base stays unpenalized so ego and leader effects are not pushed onto neighbors
    joint = Joint(model.base_net, model.other_net)
    model.val_mse, _ = train_nets(joint, data["train"], data["val"], lam, epochs, batch, seed, free=2)

    h, ok = model.contributions(train)
    model.ok_share = ok.mean(axis=0)
    model.slot_mean = h.sum(axis=0) / np.maximum(ok.sum(axis=0), 1)
    return model


def fit(table, tau=1.0, lam=1e-3, seed=0, device=None, max_rows=None, ego_history=True) -> Model:
    """Fit on the rows of split "train", stop early on split "val"."""
    return fit_design(design(table, tau), tau, lam, seed, device, max_rows, ego_history)


def window_drops(model, frame, window_s=20.0) -> pd.DataFrame:
    """Drop of every slot on each window of window_s seconds.

    drop is the increase in squared error ((m/s^2)^2) when h_j is set to its training mean.
    threshold is the 95th percentile of the hard decoy drops.
    """
    error, h, ok = model.error(frame)
    track = frame["track"].to_numpy()
    t = frame["t"].to_numpy()
    width = int(round(window_s * 1000))
    steps = int(round(window_s / DT))
    first = frame.groupby("track")["t"].transform("min").to_numpy()
    index = (t - first) // width
    keys = pd.DataFrame({"track": track, "start": first + index * width})
    code = keys.groupby(["track", "start"], sort=True).ngroup().to_numpy()
    windows = keys.drop_duplicates().sort_values(["track", "start"])
    m = len(windows)

    out = []
    for j, slot in enumerate(ALL_SLOTS):
        change = np.where(ok[:, j], model.slot_mean[j] - h[:, j], 0.0)
        increase = (error + change) ** 2 - error ** 2
        n = np.bincount(code, weights=ok[:, j], minlength=m).astype(int)
        total = np.bincount(code, weights=increase, minlength=m)
        keep = n >= steps // 4
        out.append(pd.DataFrame({
            "track": windows["track"].to_numpy()[keep],
            "t_start": windows["start"].to_numpy()[keep],
            "t_end": windows["start"].to_numpy()[keep] + width - int(DT * 1000),
            "slot": slot, "n": n[keep], "drop": total[keep] / n[keep]}))
    out = pd.concat(out, ignore_index=True)

    # short windows are noisier, so one threshold per window size class
    size = np.digitize(out["n"], [steps // 2, 3 * steps // 4])
    hard = out["slot"].isin(decoys.HARD).to_numpy()
    if not hard.any():
        raise ValueError("no window with a hard decoy, cannot set a threshold")
    threshold = np.empty(len(out))
    for c in range(3):
        reference = out["drop"].to_numpy()[hard & (size == c)]
        if len(reference) < 20:
            reference = out["drop"].to_numpy()[hard]
        threshold[size == c] = np.quantile(reference, LEVEL)
    out["threshold"] = threshold
    out["supported"] = out["drop"] > out["threshold"]
    return out


def link_scores(model, table, window_s=20.0, split=None) -> pd.DataFrame:
    """One row per (track, window, tested slot), times in ms.

    Use a held-out split: split=None mixes in training rows.
    """
    drops = window_drops(model, design(table, model.tau, split), window_s)
    drops = drops[drops["slot"].isin(TESTED)]
    return drops.sort_values(["track", "t_start"], kind="stable").reset_index(drop=True)


def summarize(drops, n_boot=1000, seed=0) -> pd.DataFrame:
    """Share of supported windows per slot, with a 95 % bootstrap over tracks."""
    rng = np.random.default_rng(seed)
    tracks, code = np.unique(drops["track"].to_numpy(), return_inverse=True)
    m = len(tracks)
    weights = np.array([np.bincount(rng.integers(0, m, m), minlength=m) for _ in range(n_boot)])
    groups = [(slot, (drops["slot"] == slot).to_numpy()) for slot in ALL_SLOTS if slot != "lead"]
    groups.insert(0, ("lead", (drops["slot"] == "lead").to_numpy()))
    groups.append(("decoy_hard_all", drops["slot"].isin(decoys.HARD).to_numpy()))
    out = []
    for slot, mine in groups:
        if not mine.any():
            continue
        hits = np.bincount(code[mine], weights=drops["supported"].to_numpy(float)[mine], minlength=m)
        count = np.bincount(code[mine], minlength=m).astype(float)
        total = weights @ count
        share = (weights @ hits)[total > 0] / total[total > 0]
        lo, hi = np.quantile(share, [0.025, 0.975])
        kind = ("sentinel" if slot == SENTINEL else "decoy" if slot.startswith("decoy")
                else "leader" if slot == "lead" else "real")
        out.append(dict(slot=slot, kind=kind, share=hits.sum() / count.sum(), lo=lo, hi=hi,
                        n_windows=int(count.sum()), n_tracks=int((count > 0).sum()),
                        mean_drop=drops["drop"].to_numpy()[mine].mean()))
    return pd.DataFrame(out)


def slot_summary(model, table, window_s=20.0, split=None, n_boot=1000, seed=0) -> pd.DataFrame:
    """summarize() for all slots, plus the share of usable rows."""
    frame = design(table, model.tau, split)
    out = summarize(window_drops(model, frame, window_s), n_boot, seed)
    _, ok = inputs(frame, ALL_SLOTS)
    share = dict(zip(ALL_SLOTS, ok.mean(axis=0)))
    share["decoy_hard_all"] = np.mean([share[s] for s in decoys.HARD])
    out["availability"] = out["slot"].map(share)
    return out


def plot_support(table, path):
    import matplotlib.pyplot as plt

    colors = {"leader": "0.3", "real": "tab:blue", "sentinel": "tab:orange", "decoy": "0.65"}
    sets = table[["site", "split"]].drop_duplicates().values.tolist()
    fig, axes = plt.subplots(len(sets), 1, figsize=(9, 3.2 * len(sets)), squeeze=False, layout="constrained")
    for ax, (site, split) in zip(axes[:, 0], sets):
        part = table[(table["site"] == site) & (table["split"] == split)]
        slots = list(pd.unique(part["slot"]))
        runs = list(part[["ego_history", "seed"]].drop_duplicates().itertuples(index=False))
        for k, (ego, seed) in enumerate(runs):
            one = part[(part["ego_history"] == ego) & (part["seed"] == seed)].set_index("slot").reindex(slots)
            at = np.arange(len(slots)) + 0.15 * (k - (len(runs) - 1) / 2)
            for x, (_, row) in zip(at, one.iterrows()):
                if np.isfinite(row["share"]):
                    error = [[max(row["share"] - row["lo"], 0)], [max(row["hi"] - row["share"], 0)]]
                    ax.errorbar(x, row["share"], error, fmt="o" if ego else "x", ms=4,
                                color=colors[row["kind"]])
        ax.axhline(1 - LEVEL, color="k", lw=0.8, ls="--")
        ax.set_xticks(range(len(slots)), slots, rotation=30, ha="right")
        ax.set_ylabel("share of supported windows")
        ax.set_title(f"{site} {split} (dots: one per seed; cross: without ego history; 95 % bootstrap over tracks)")
        ax.set_ylim(bottom=0)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_contributions(models, frame, path):
    """Plot h_j against dv_lag, with gap and ego speed at their training medians."""
    import matplotlib.pyplot as plt

    train = frame[frame["split"] == "train"]
    fig, axes = plt.subplots(2, 5, figsize=(14, 5.5), sharey=True, layout="constrained")
    for ax, slot in zip(axes.ravel(), ALL_SLOTS):
        part = train[train[f"{slot}_ok"].astype(bool)]
        if len(part):
            dv = np.linspace(*np.nanquantile(part[f"{slot}_dv_lag"], [0.02, 0.98]), 80)
            grid = {"v_lag": np.full(len(dv), part["v_lag"].median()),
                    f"{slot}_dv_lag": dv,
                    f"{slot}_s_lag": np.full(len(dv), part[f"{slot}_s_lag"].median()),
                    f"{slot}_ok": np.ones(len(dv), bool)}
            for model in models:
                h, _ = model.contributions(grid, (slot,))
                ax.plot(dv, h[:, 0], label=f"seed {model.seed}")
        ax.axhline(0, color="k", lw=0.5)
        ax.set_title(slot)
        ax.set_xlabel("dv at t - tau (m/s)")
    for ax in axes[:, 0]:
        ax.set_ylabel("contribution (m/s$^2$)")
    axes[0, 0].legend(fontsize=8)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", default="data/processed")
    parser.add_argument("--out", default="results")
    parser.add_argument("--runs", default="runs")
    parser.add_argument("--taus", type=float, nargs="+", default=[1.0, 1.2, 1.5])
    parser.add_argument("--lams", type=float, nargs="+", default=[1e-3, 1e-2])
    parser.add_argument("--threads", type=int, help="torch threads on cpu")
    parser.add_argument("--seeds", type=int, default=3)
    parser.add_argument("--baseline-taus", type=float, nargs="+", help="default: same as --taus")
    parser.add_argument("--device")
    parser.add_argument("--max-rows", type=int, help="cap on training and validation rows")
    parser.add_argument("--epochs", type=int, default=EPOCHS)
    parser.add_argument("--batch", type=int, default=BATCH)
    parser.add_argument("--window", type=float, default=20.0)
    parser.add_argument("--n-boot", type=int, default=1000)
    args = parser.parse_args()

    import matplotlib
    matplotlib.use("Agg")

    if args.threads:
        torch.set_num_threads(args.threads)
    data, out, runs = Path(args.data), Path(args.out), Path(args.runs)
    for folder in (out / "tables", out / "figures", runs):
        folder.mkdir(parents=True, exist_ok=True)
    device = default_device(args.device)
    df = baselines.load(data / "i-80.parquet")
    rows = metrics.eligible(df)
    split = df["split"].to_numpy()
    masks = {name: rows & (split == name) for name in ("train", "val", "test")}
    for name, mask in masks.items():
        print(f"i-80 {name}: {mask.sum()} eligible rows, {df.loc[mask, 'track'].nunique()} tracks", flush=True)
        if not mask.any():
            raise SystemExit(f"no eligible row in split {name}, check the processed table")

    # tau and lambda chosen on validation error, first seed only
    grid, best = [], None
    for tau in args.taus:
        frame = design(df, tau)
        for lam in args.lams:
            start = time.time()
            model = fit_design(frame, tau, lam, 0, device, args.max_rows, True, args.epochs, args.batch)
            seconds = time.time() - start
            grid.append(dict(tau=tau, lam=lam, val_mse=model.val_mse, seconds=seconds))
            print(f"tau={tau} lam={lam}: val mse {model.val_mse:.5f}, {seconds:.0f}s", flush=True)
            if best is None or model.val_mse < best[0].val_mse:
                best = (model, frame)
    pd.DataFrame(grid).to_csv(out / "tables" / "model_grid.csv", index=False)
    first, frame = best
    tau, lam = first.tau, first.lam
    print(f"chosen: tau={tau} lam={lam}", flush=True)

    models = [first]
    for seed in range(1, args.seeds):
        start = time.time()
        models.append(fit_design(frame, tau, lam, seed, device, args.max_rows, True, args.epochs, args.batch))
        print(f"seed {seed}: val mse {models[-1].val_mse:.5f}, {time.time() - start:.0f}s", flush=True)
    plot_contributions(models, frame, out / "figures" / "contributions.png")
    without = fit_design(frame, tau, lam, 0, device, args.max_rows, False, args.epochs, args.batch)
    print(f"without ego history: val mse {without.val_mse:.5f}", flush=True)
    for model in models:
        model.name = f"M-s{model.seed}"
        model.save(runs / f"model_s{model.seed}.pt")
    without.name = "M-noego"
    without.save(runs / "model_noego.pt")

    compared = [baselines.Zero()]
    baseline_taus = args.baseline_taus or [tau]
    try:
        compared += baselines.calibrate("ovrv", "B1", df, masks["train"], masks["val"], baseline_taus)[:2]
        compared.append(baselines.fit_b1h(df, masks["train"], masks["val"], baseline_taus)[0])
        compared.append(baselines.fit_b3(df, masks["train"], masks["val"], baseline_taus)[0])
    except (KeyError, ValueError, TypeError) as problem:
        print(f"some baselines could not be fitted: {problem!r}", flush=True)

    sets = [("i-80", "test", df)]
    if (data / "us-101.parquet").exists():
        sets.append(("us-101", "external", baselines.load(data / "us-101.parquet")))
    else:
        print("us-101 table not found, skipped")

    scores, differences, support = [], [], []
    for site, name, table in sets:
        mask = metrics.eligible(table) & (table["split"].to_numpy() == name)
        print(f"scoring {site} {name}: {mask.sum()} rows", flush=True)
        score, difference = metrics.evaluate(compared + models + [without], table, mask, n_boot=args.n_boot)
        for part, store in ((score, scores), (difference, differences)):
            part.insert(0, "split", name)
            part.insert(0, "site", site)
            store.append(part)
        frame = design(table, tau, name)
        for model in models + [without]:
            part = summarize(window_drops(model, frame, args.window), args.n_boot)
            _, ok = inputs(frame, ALL_SLOTS)
            share = dict(zip(ALL_SLOTS, ok.mean(axis=0)))
            share["decoy_hard_all"] = np.mean([share[q] for q in decoys.HARD])
            part["availability"] = part["slot"].map(share)
            for i, (column, value) in enumerate((("site", site), ("split", name), ("seed", model.seed),
                                                 ("tau", tau), ("lam", lam),
                                                 ("ego_history", model.ego_history))):
                part.insert(i, column, value)
            support.append(part)
    scores = pd.concat(scores, ignore_index=True)
    support = pd.concat(support, ignore_index=True)
    scores.to_csv(out / "tables" / "model_scores.csv", index=False)
    pd.concat(differences, ignore_index=True).to_csv(out / "tables" / "model_differences.csv", index=False)
    support.to_csv(out / "tables" / "slot_support.csv", index=False)
    plot_support(support, out / "figures" / "slot_support.png")
    print(scores.to_string(index=False))
    print(support.to_string(index=False))


if __name__ == "__main__":
    main()
