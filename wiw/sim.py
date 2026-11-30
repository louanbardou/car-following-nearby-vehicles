"""Multi-lane car-following simulator with a known influence graph.

No lane changes. SI units, 10 Hz.
"""
from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.signal import lfilter

from wiw.common import DT, MAX_RANGE, add_neighbors, kinematics

LINK_SLOTS = ("lead2", "left_lead", "right_lead")
FORMS = ("linear", "saturating", "gap")

# uniform ranges of the driver parameters
LENGTH = (3.8, 5.5)  # m
OVFL = {
    "alpha": (0.6, 0.9),  # 1/s
    "beta": (60.0, 120.0),  # m^2/s
    "vmax": (14.0, 17.0),  # m/s
    "sc": (17.0, 21.0),  # m, gap at the inflection of V
    "w": (16.0, 20.0),  # m
}
IDM = {
    "v0": (18.0, 28.0),  # m/s
    "T": (1.4, 2.0),  # s
    "s0": (2.0, 3.5),  # m
    "amax": (1.0, 1.6),  # m/s^2
    "bcomf": (1.0, 2.0),  # m/s^2
}
OVFL_STOP = 2.0  # m, V is zero below this gap
OVFL_FLOOR = 10.0  # m, smallest gap used in the follow-the-leader term
SAT_SPEED = 2.0  # m/s, scale of the saturating link
GAP_SCALE = 30.0  # m, scale of the gap-dependent link
ACCEL_LIMITS = (-8.0, 4.0)  # m/s^2
MIN_GAP = 0.5  # m
NEAR_GAP = 6.0  # m, below this gap the emergency cap applies
STOP_GAP = 3.0  # m, gap that emergency braking tries to keep
EMERGENCY = 2.0  # m/s^2, required deceleration that also triggers braking
RAMP = 20.0  # s, the head perturbation grows from zero over this time
N_WAVES = 8


@dataclass(frozen=True)
class SimConfig:
    lanes: int = 4
    vehicles: int = 30  # per lane, head included
    duration: float = 220.0  # recorded time (s)
    warmup: float = 60.0  # discarded time (s)
    mean_speed: float = 7.0  # m/s
    excitation: float = 2.0  # std of the head speed (m/s), before saturation
    lane_corr: float = 0.5  # correlation of the head perturbations between lanes
    periods: tuple = (30.0, 90.0)  # s, head perturbation
    models: tuple = ("ovfl", "idm")
    tau: tuple = (0.4, 0.7)  # reaction delay range (s)
    link_fraction: float = 0.6
    slots: tuple = LINK_SLOTS
    forms: tuple = FORMS
    strength: tuple = (0.2, 0.5)  # link gain range (1/s)
    process_std: float = 0.2  # acceleration noise (m/s^2)
    process_corr: float = 0.5  # its correlation time (s), 0 for white
    noise_std: float = 0.1  # position measurement noise (m)
    noise_corr: float = 0.5  # its correlation time (s), 0 for white
    smooth_window: float = 0.9  # s, see wiw.common.kinematics
    causal: bool = False
    valid_margin: float = 2.0  # s of boundary-free history needed for a valid row


def ovfl_speed(s, vmax, sc, w):
    """Optimal velocity V(gap)."""
    t0 = np.tanh((sc - OVFL_STOP) / w)
    return vmax * np.maximum(np.tanh((s - sc) / w) + t0, 0.0) / (1.0 + t0)


def ovfl_accel(s, v, v_lead, alpha, beta, vmax, sc, w):
    return (alpha * (ovfl_speed(s, vmax, sc, w) - v)
            + beta * (v_lead - v) / np.maximum(s, OVFL_FLOOR) ** 2)


def idm_accel(s, v, v_lead, v0, T, s0, amax, bcomf):
    wanted = s0 + np.maximum(v * T + v * (v - v_lead) / (2 * np.sqrt(amax * bcomf)), 0.0)
    return amax * (1 - (v / v0) ** 4 - (wanted / np.maximum(s, 0.1)) ** 2)


def link_term(form, dv, gap):
    """Extra acceleration per unit strength. All forms vanish when dv = 0."""
    if form == "linear":
        return dv
    if form == "saturating":
        return SAT_SPEED * np.tanh(dv / SAT_SPEED)
    if form == "gap":
        return dv / (1 + (np.maximum(gap, 0.0) / GAP_SCALE) ** 2)
    raise ValueError(f"unknown link form {form}")


def _check(cfg):
    if cfg.lanes < 1 or cfg.vehicles < 4:
        raise ValueError("need at least 1 lane and 4 vehicles per lane")
    if not 0 <= cfg.lane_corr <= 1:
        raise ValueError("lane_corr must be in [0, 1]")
    if cfg.tau[0] < DT or cfg.tau[1] < cfg.tau[0]:
        raise ValueError("bad tau range")
    if set(cfg.models) - {"ovfl", "idm"} or set(cfg.slots) - set(LINK_SLOTS) or set(cfg.forms) - set(FORMS):
        raise ValueError("unknown model, slot or form")
    if cfg.warmup < max(cfg.smooth_window, cfg.valid_margin, cfg.tau[1]):
        raise ValueError("warmup is too short")


def _drivers(cfg, rng, link_rng):
    """One row per vehicle, lane by lane from tail to head."""
    n = cfg.lanes * cfg.vehicles
    lane = np.repeat(np.arange(1, cfg.lanes + 1), cfg.vehicles)
    rank = np.tile(np.arange(cfg.vehicles)[::-1], cfg.lanes)  # 0 is the head
    model = np.asarray(cfg.models)[rng.integers(len(cfg.models), size=n)]
    model = np.where(rank == 0, "head", model)
    lo, hi = (int(round(t / DT)) for t in cfg.tau)
    delay = rng.integers(lo, hi + 1, size=n)
    columns = {"track": np.arange(n), "lane": lane, "rank": rank, "model": model,
               "tau": np.where(rank == 0, np.nan, delay * DT),
               "length": rng.uniform(*LENGTH, size=n)}
    for family, ranges in (("ovfl", OVFL), ("idm", IDM)):
        for name, limits in ranges.items():
            columns[name] = np.where(model == family, rng.uniform(*limits, size=n), np.nan)

    # draw for every vehicle so that link settings do not shift the others
    u, pick_slot, pick_form, pick_gain = link_rng.random((4, n))
    slot = np.full(n, "none", dtype=object)
    form = np.full(n, "none", dtype=object)
    strength = np.zeros(n)
    for i in range(n):
        if rank[i] < 2 or u[i] >= cfg.link_fraction or not cfg.forms:
            continue
        options = [s for s in cfg.slots
                   if not (s == "left_lead" and lane[i] == 1)
                   and not (s == "right_lead" and lane[i] == cfg.lanes)]
        if not options:
            continue
        slot[i] = options[int(pick_slot[i] * len(options))]
        form[i] = cfg.forms[int(pick_form[i] * len(cfg.forms))]
        strength[i] = cfg.strength[0] + pick_gain[i] * (cfg.strength[1] - cfg.strength[0])
    columns.update(slot=slot, strength=strength, form=form)
    return pd.DataFrame(columns), delay


def _head_speed(cfg, rng, steps):
    """Speed of the head vehicles, shape (steps, lanes)."""
    t = np.arange(steps) * DT

    def waves(count):
        period = rng.uniform(*cfg.periods, size=(count, N_WAVES))
        phase = rng.uniform(0, 2 * np.pi, size=(count, N_WAVES))
        angle = 2 * np.pi * t[:, None, None] / period + phase
        return np.sqrt(2 / N_WAVES) * np.cos(angle).sum(axis=2)

    shared, own = waves(1), waves(cfg.lanes)
    z = np.sqrt(cfg.lane_corr) * shared + np.sqrt(1 - cfg.lane_corr) * own
    z *= np.minimum(t / RAMP, 1.0)[:, None]
    limit = 0.95 * cfg.mean_speed  # soft, symmetric saturation
    return cfg.mean_speed + limit * np.tanh(cfg.excitation * z / limit)


def _ar_noise(rng, shape, std, corr):
    """Stationary AR(1) noise along the first axis."""
    rho = np.exp(-DT / corr) if corr > 0 else 0.0
    e = rng.standard_normal(shape) * std
    e[1:] *= np.sqrt(1 - rho ** 2)
    return lfilter([1.0], [1.0, -rho], e, axis=0)


def _equilibrium_gap(d, v):
    t0 = np.tanh((d.sc - OVFL_STOP) / d.w)
    r = np.clip(v / d.vmax * (1 + t0) - t0, -0.999, 0.999)
    ovfl = d.sc + d.w * np.arctanh(r)
    idm = (d.s0 + v * d["T"]) / np.sqrt(np.clip(1 - (v / d.v0) ** 4, 0.05, None))
    gap = np.where(d.model == "ovfl", ovfl, idm)
    return np.where(d.model == "head", 0.0, np.maximum(gap, 3.0))


def _run(cfg, seed):
    """Integrate the dynamics. Arrays are (steps, vehicles), warmup included."""
    _check(cfg)
    rngs = [np.random.default_rng(s) for s in np.random.SeedSequence(seed).spawn(5)]
    driver_rng, link_rng, head_rng, process_rng, measure_rng = rngs
    d, delay = _drivers(cfg, driver_rng, link_rng)

    start = int(round(cfg.warmup / DT))
    record = int(round(cfg.duration / DT))
    pad = int(round(cfg.smooth_window / DT))
    steps = start + record + pad
    n = len(d)
    index = np.arange(n)
    lane = d.lane.to_numpy()
    length = d.length.to_numpy()
    head = d["rank"].to_numpy() == 0
    follower = ~head
    leader = np.where(head, index, index + 1)

    x = np.zeros((steps, n))
    v = np.zeros((steps, n))
    a = np.zeros((steps, n))
    gap_clipped = np.zeros((steps, n), bool)
    braking = np.zeros((steps, n), bool)  # emergency braking
    used = np.full((steps, n), -1)  # linked neighbor seen at each step

    head_v = _head_speed(cfg, head_rng, steps + 1)
    process = _ar_noise(process_rng, (steps, n), cfg.process_std, cfg.process_corr)

    # start at equilibrium, with a random offset between lanes
    spacing = _equilibrium_gap(d, cfg.mean_speed) + np.where(head, 0.0, length[leader])
    for l in range(1, cfg.lanes + 1):
        m = np.flatnonzero(lane == l)
        behind = np.cumsum(spacing[m][::-1])[::-1]
        x[0, m] = behind.max() - behind
    for l in range(1, cfg.lanes + 1):
        m = lane == l
        x[0, m] += x[0].max() - x[0, m].max() + head_rng.uniform(0, 15)
    x[0] -= x[0].min()
    v[0] = np.where(head, head_v[0, lane - 1], cfg.mean_speed)

    p = {name: d[name].to_numpy(float) for name in (*OVFL, *IDM)}
    is_ovfl = d.model.to_numpy() == "ovfl"
    ovfl_i = np.flatnonzero(is_ovfl)
    idm_i = np.flatnonzero(d.model.to_numpy() == "idm")

    slot = d.slot.to_numpy()
    linked = np.flatnonzero(slot != "none")
    offset = np.select([slot == "left_lead", slot == "right_lead"], [-1, 1], 0)
    target = (lane + offset)[linked]
    second = slot[linked] == "lead2"
    form = d.form.to_numpy()[linked]
    gain = d.strength.to_numpy()[linked]
    by_form = [(f, np.flatnonzero(form == f)) for f in FORMS if np.any(form == f)]
    far = 1e6  # separates the lanes in the sort key

    for k in range(steps):
        # same neighbor rule as add_neighbors
        if len(linked):
            key = lane * far + x[k]  # sorted, since no vehicle overtakes in its lane
            j = np.searchsorted(key, target * far + x[k, linked], side="right")
            j = np.minimum(np.where(second, linked + 2, j), n - 1)
            found = (lane[j] == target) & (np.abs(x[k, j] - x[k, linked]) <= MAX_RANGE)
            used[k, linked] = np.where(found, j, -1)

        past = np.maximum(k - delay, 0)
        x_own, v_own = x[past, index], v[past, index]
        gap = x[past, leader] - length[leader] - x_own
        v_lead = v[past, leader]

        acc = np.zeros(n)
        for rows, f, names in ((ovfl_i, ovfl_accel, OVFL), (idm_i, idm_accel, IDM)):
            acc[rows] = f(gap[rows], v_own[rows], v_lead[rows], *(p[q][rows] for q in names))

        if len(linked):
            when = past[linked]
            j = used[when, linked]
            dv = np.where(j >= 0, v[when, j] - v_own[linked], 0.0)
            link_gap = x[when, j] - length[j] - x_own[linked]
            for f, rows in by_form:
                acc[linked[rows]] += gain[rows] * link_term(f, dv[rows], link_gap[rows])

        acc += process[k]
        # emergency braking has no reaction delay
        now = x[k, leader] - length[leader] - x[k]
        closing = v[k] - v[k, leader]
        needed = np.maximum(closing, 0.0) ** 2 / (2 * np.maximum(now - STOP_GAP, 0.5))
        cap = np.where(needed > EMERGENCY, -needed, np.inf)
        cap = np.where(now < NEAR_GAP, np.minimum(cap, now - STOP_GAP - 2 * closing), cap)
        braking[k] = follower & (acc > cap)
        acc = np.where(braking[k], cap, acc)
        acc = np.clip(acc, *ACCEL_LIMITS)
        acc = np.maximum(acc, -v[k] / DT)  # no reversing
        acc[head] = (head_v[k + 1] - head_v[k]) / DT
        a[k] = acc
        if k == steps - 1:
            break

        v_new = np.maximum(v[k] + acc * DT, 0.0)
        x_new = x[k] + 0.5 * (v[k] + v_new) * DT
        # last resort against collisions, normally unused
        while True:
            limit = x_new[leader] - length[leader] - MIN_GAP
            hit = follower & (x_new > limit + 1e-9)
            if not hit.any():
                break
            x_new[hit] = limit[hit]
            v_new[hit] = np.minimum(v_new[hit], v_new[leader][hit])
            gap_clipped[k, hit] = True
        a[k] = np.where(gap_clipped[k], (v_new - v[k]) / DT, a[k])
        x[k + 1], v[k + 1] = x_new, v_new

    noise = _ar_noise(measure_rng, (steps, n), cfg.noise_std, cfg.noise_corr)
    return dict(drivers=d, x=x, v=v, a=a, used=used, noise=noise, braking=braking,
                gap_clipped=gap_clipped, start=start, record=record, pad=pad)


def _inside(x, cfg):
    """True where each existing adjacent lane has vehicles both ahead of and behind the ego."""
    ok = np.ones(x.shape, bool)
    for l in range(cfg.lanes):
        mine = slice(l * cfg.vehicles, (l + 1) * cfg.vehicles)
        for other in (l - 1, l + 1):
            if 0 <= other < cfg.lanes:
                tail = x[:, other * cfg.vehicles, None]
                front = x[:, (other + 1) * cfg.vehicles - 1, None]
                ok[:, mine] &= (x[:, mine] >= tail) & (x[:, mine] < front)
    return ok


def simulate(config: SimConfig = SimConfig(), seed: int = 0, noise_free: bool = False):
    """Return (table, truth), with truth giving the extra link of each track.

    a at time t is applied between t and t + DT.
    """
    run = _run(config, seed)
    d, start, record, pad = run["drivers"], run["start"], run["record"], run["pad"]
    n = len(d)
    keep = slice(start, start + record)

    wide = slice(start - pad, start + record + pad)
    seen = run["x"] + run["noise"]
    if noise_free:
        x, v, a = (run[q][keep] for q in ("x", "v", "a"))
    else:
        out = [np.stack(z, axis=1) for z in zip(*(
            kinematics(seen[wide, i], window=config.smooth_window, causal=config.causal)
            for i in range(n)))]
        x, v, a = (z[pad:pad + record] for z in out)
        seen[keep] = x

    # valid: no artificial boundary effect during the last valid_margin seconds
    ok = _inside(run["x"], config)
    if not noise_free:
        ok &= _inside(seen, config)
    bad = ~ok | run["gap_clipped"]
    count = np.vstack([np.zeros((1, n), int), np.cumsum(bad, axis=0)])
    margin = int(round(config.valid_margin / DT))
    rows = np.arange(start, start + record)
    valid = count[rows + 1] == count[rows - margin]
    rank = d["rank"].to_numpy()
    valid &= (rank >= 2) & (rank < config.vehicles - 1)  # head, no lead2, no follower
    valid &= np.isfinite(x) & np.isfinite(v) & np.isfinite(a)

    def long(z):
        return z.T.ravel()

    table = pd.DataFrame({
        "site": "sim", "period": 0,
        "track": np.repeat(np.arange(n), record),
        "t": np.tile(np.arange(record) * int(DT * 1000), n),
        "lane": np.repeat(d.lane.to_numpy(), record),
        "x": long(x),
        "length": np.repeat(d.length.to_numpy(), record),
        "v": long(v), "a": long(a), "valid": long(valid), "split": "train",
    })
    table = add_neighbors(table)

    follower = rank > 0
    applied, speed = run["a"][keep][:, follower], run["v"][keep][:, follower]
    gaps = run["x"][:, 1:] - d.length.to_numpy()[1:] - run["x"][:, :-1]
    gaps = gaps[:, d.lane.to_numpy()[1:] == d.lane.to_numpy()[:-1]]
    # how often the observed neighbor is not the one driving the link
    wrong = total = 0
    for name in LINK_SLOTS:
        tracks = d.track[d.slot == name].to_numpy()
        if len(tracks):
            ids = table[f"{name}_id"].to_numpy().reshape(n, record)[tracks]
            mask = valid.T[tracks]
            wrong += int(((ids != run["used"][keep].T[tracks]) & mask).sum())
            total += int(mask.sum())
    table.attrs = {
        "follower_samples": int(applied.size),
        "clip_accel": int(((applied <= ACCEL_LIMITS[0]) | (applied >= ACCEL_LIMITS[1])).sum()),
        "clip_speed": int(((speed + applied * DT <= 1e-9) & (speed > 1e-9)).sum()),
        "emergency": int(run["braking"][keep][:, follower].sum()),
        "clip_gap": int(run["gap_clipped"].sum()),  # whole run, warmup included
        "stopped": int((speed < 0.1).sum()),
        "min_gap": float(gaps.min()),  # whole run, true positions
        "link_id_mismatch": wrong / total if total else 0.0,
    }

    first = ["track", "slot", "strength", "form", "model", "lane", "tau"]
    truth = d[first + [c for c in d.columns if c not in first and c != "rank"]].copy()
    return table, truth


def space_time_figure(low: float = 0.1, high: float = 5.0, config: SimConfig = SimConfig(),
                      seed: int = 0, lane: int = 2):
    """Space-time diagram of one lane at low and high excitation."""
    from dataclasses import replace

    import matplotlib.pyplot as plt

    tables = [simulate(replace(config, excitation=e), seed, noise_free=True)[0] for e in (low, high)]
    top = max(t.v.max() for t in tables)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharey=True, layout="constrained")
    for ax, table, e in zip(axes, tables, (low, high)):
        part = table[table.lane == lane]
        points = ax.scatter(part.t / 1000, part.x, c=part.v, s=0.3, vmin=0, vmax=top,
                            cmap="viridis", rasterized=True)
        ax.set_title(f"excitation {e:g} m/s, lane {lane}")
        ax.set_xlabel("time (s)")
    axes[0].set_ylabel("position (m)")
    fig.colorbar(points, ax=axes, label="speed (m/s)")
    return fig
