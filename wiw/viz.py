"""GIFs of the decoy test on I-80 and in simulation.

python -m wiw.viz [g1 g2]
"""
import argparse
import subprocess
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.cm import ScalarMappable
from matplotlib.collections import PolyCollection
from matplotlib.colors import Normalize
from matplotlib.patches import FancyArrowPatch, Rectangle
from matplotlib.path import Path as Curve
from matplotlib.patheffects import Normal, Stroke

ROOT = Path(__file__).resolve().parent.parent
SLOTS = ("lead2", "follow", "left_lead", "right_lead", "adj_rear")
LINK_COLUMNS = ("track", "t_start", "t_end", "slot", "drop", "threshold")
SLOT_NAMES = {"lead2": "second leader", "follow": "follower", "left_lead": "left leader",
              "right_lead": "right leader", "adj_rear": "adjacent rear"}

STEP = 100        # ms between samples
FPS = 10
SPEEDUP = 2       # data seconds per second of animation
KMH = 3.6
MAX_BYTES = 8_000_000

ORANGE = "#D55E00"
PURPLE = "#CC79A7"
BLACK = "#111111"
ROAD = "#efefec"
SPEED_MAP = plt.get_cmap("viridis")
STYLES = {
    "lead2": dict(color=ORANGE, linestyle="-", linewidth=2.6),
    "follow": dict(color=PURPLE, linestyle="-", linewidth=2.8),
    "other": dict(color=BLACK, linestyle="-", linewidth=2.3),
    "true": dict(color=BLACK, linestyle="-", linewidth=2.4),
    "hit": dict(color=ORANGE, linestyle="-", linewidth=2.6),
    "false": dict(color=PURPLE, linestyle="-", linewidth=2.8),
}
HALF_WIDTH = 0.23  # half height of a vehicle, in lane units
# arrow end along the driver: 0 rear, 1 front
ARRIVAL = {"lead2": 0.55, "follow": 0.3, "left_lead": 0.9, "right_lead": 0.9, "adj_rear": 0.1}


def input_paths(root: Path) -> dict:
    return {
        "data": root / "data" / "processed" / "i-80.parquet",
        "links": root / "results" / "tables" / "links_i80.parquet",
        "sim_links": root / "results" / "tables" / "sim_links.parquet",
        "sim_low": root / "runs" / "sim_example_low.parquet",
        "sim_high": root / "runs" / "sim_example_high.parquet",
    }


NEEDED = {"g1": ("data", "links"), "g2": ("sim_links", "sim_low", "sim_high")}


def check_inputs(paths: dict, figures) -> None:
    missing = [str(paths[k]) for f in figures for k in NEEDED[f] if not paths[k].exists()]
    if missing:
        raise FileNotFoundError("missing input files:\n  " + "\n  ".join(missing))


def check_links(links: pd.DataFrame, extra=()) -> pd.DataFrame:
    """Check the columns and add the passed flag."""
    missing = [c for c in (*LINK_COLUMNS, *extra) if c not in links]
    if missing:
        raise ValueError(f"link table lacks columns {missing}")
    bad = set(links.slot) - set(SLOTS)
    if bad:
        raise ValueError(f"unknown slots {sorted(bad)}")
    if links[["drop", "threshold"]].isna().any().any():
        raise ValueError("drop or threshold has missing values")
    return links.assign(passed=links["drop"] > links["threshold"])


def read_traffic(path: Path, split: str | None = None) -> pd.DataFrame:
    columns = ["track", "t", "lane", "x", "length", "v"] + [f"{s}_id" for s in SLOTS]
    filters = [("split", "==", split)] if split else None
    df = pd.read_parquet(path, columns=columns, filters=filters)
    return df.sort_values(["track", "t"]).reset_index(drop=True)


def sim_drops(paths: dict, root: Path) -> pd.DataFrame:
    """Simulation links with drop and threshold, cached under runs/."""
    links = pd.read_parquet(paths["sim_links"])
    if {"drop", "threshold"} <= set(links.columns):
        return links
    cache = root / "runs" / "viz_sim_drops.parquet"
    sources = [paths[k] for k in ("sim_links", "sim_low", "sim_high")] + [root / "runs" / "model_s0.pt"]
    if cache.exists() and all(cache.stat().st_mtime > p.stat().st_mtime for p in sources):
        return pd.read_parquet(cache)

    from wiw import model
    from wiw.identify import PRESETS

    tau = model.load(root / "runs" / "model_s0.pt", device="cpu").tau
    out = []
    for name in ("low", "high"):
        table = pd.read_parquet(paths[f"sim_{name}"])
        fitted = model.fit(table, tau=tau, seed=0, device="cpu", max_rows=PRESETS["full"]["max_rows"])
        scores = model.link_scores(fitted, table, window_s=20.0, split="test")
        out.append(scores.assign(excitation=name))
    keys = ["excitation", "track", "t_start", "t_end", "slot"]
    merged = links.merge(pd.concat(out)[keys + ["drop", "threshold"]], on=keys, how="left")
    if merged["drop"].isna().any() or sum(map(len, out)) != len(links):
        raise ValueError("recomputed windows do not match sim_links.parquet")
    merged.to_parquet(cache, index=False)
    return merged


def expand_links(df: pd.DataFrame, links: pd.DataFrame) -> pd.DataFrame:
    """One row per driver, time and slot; the latest window wins."""
    extra = [c for c in ("truth",) if c in links]
    rows = df[["track", "t", "lane", "x", "length"] + [f"{s}_id" for s in SLOTS]]
    position = df[["track", "t", "lane", "x", "length"]].rename(
        columns={"track": "nb", "lane": "nb_lane", "x": "nb_x", "length": "nb_length"})
    out = []
    for slot in SLOTS:
        part = links.loc[links.slot == slot, ["track", "t_start", "t_end", "passed", *extra]]
        m = rows[["track", "t", "lane", "x", "length", f"{slot}_id"]].merge(part, on="track")
        m = m[(m.t >= m.t_start) & (m.t <= m.t_end)]
        m = m.sort_values("t_start", kind="stable").drop_duplicates(["track", "t"], keep="last")
        m = m.rename(columns={f"{slot}_id": "nb"}).assign(slot=slot)
        out.append(m.merge(position, on=["nb", "t"], how="left"))
    return pd.concat(out, ignore_index=True)


def separated(candidate: pd.DataFrame, chosen: list) -> bool:
    """True if the candidate stays clear of the chosen drivers."""
    for other in chosen:
        _, i, j = np.intersect1d(candidate.t.to_numpy(), other.t.to_numpy(), return_indices=True)
        dx = np.abs(candidate.x.to_numpy()[i] - other.x.to_numpy()[j])
        dlane = np.abs(candidate.lane.to_numpy()[i] - other.lane.to_numpy()[j])
        for lanes, room in ((0, 45), (1, 30), (2, 12)):
            if ((dlane == lanes) & (dx < room)).any():
                return False
    return True


def choose_focus(shown: pd.DataFrame, tracks: pd.DataFrame, count: int = 3) -> list:
    """Drivers seen longest with a scored window."""
    if not len(shown):
        return []
    score = shown.groupby("track").t.nunique()
    chosen, paths = [], []
    for track in score.sort_values(ascending=False, kind="stable").index:
        path = tracks.loc[tracks.track == track, ["t", "x", "lane"]]
        if separated(path, paths):
            chosen.append(int(track))
            paths.append(path)
        if len(chosen) == count:
            break
    return chosen


def pick_clip(df: pd.DataFrame, arrows: pd.DataFrame, seconds: float = 36.0,
              span: float = 140.0, every: float = 4.0) -> tuple:
    """Return t0, x0 and drivers where mean speed changes most."""
    df = df.sort_values("t", kind="stable")
    scored = arrows[arrows.lane > 1].sort_values("t", kind="stable")
    if not len(scored):
        raise ValueError("no scored window")
    length = int(seconds * 1000)
    t, st = df.t.to_numpy(), scored.t.to_numpy()
    x, v = df.x.to_numpy(), df.v.to_numpy()
    low, high = np.quantile(x, [0.02, 0.98])
    sections = np.arange(low, max(high - span, low) + 1, 40.0)
    starts = np.arange(st[0], max(st[-1] - length, st[0]) + 1, int(every * 1000))
    present = df.groupby("t").size()
    thin = present.index.to_numpy()[present.to_numpy() < 0.75 * present.median()]
    # full road also needed around the clip, for the space-time diagram
    margin = 15_000
    full = [t0 for t0 in starts
            if t0 - margin >= t[0] and t0 + length + margin <= t[-1]
            and not ((thin >= t0 - margin) & (thin < t0 + length + margin)).any()]
    found = []
    for x0 in sections:
        inside = (x >= x0) & (x <= x0 + span)
        speed = pd.Series(v[inside]).groupby(t[inside]).mean()
        for t0 in full:
            part = speed.loc[t0:t0 + length - STEP]
            if len(part) >= 0.9 * length / STEP:
                found.append((part.quantile(0.95) - part.quantile(0.05), int(t0), float(x0)))
    for _, t0, x0 in sorted(found, key=lambda f: -f[0]):
        a, b = np.searchsorted(st, [t0, t0 + length])
        seen = scored.iloc[a:b]
        c, d = np.searchsorted(t, [t0, t0 + length])
        window = df.iloc[c:d]
        focus = choose_focus(seen[seen.x.between(x0 + 8, x0 + span - 3)],
                             window[window.x.between(x0, x0 + span)])
        if focus:
            return t0, x0, focus
    raise ValueError("no time window with the whole road tracked and a scored driver")


def draw_arrow(ax, row, style: str):
    """Draw an arrow from the neighbor to the driver."""
    x_nb = row.nb_x - row.nb_length / 2
    x_ego = row.x - (1 - ARRIVAL[row.slot]) * row.length
    if row.nb_lane == row.lane:
        side = 1 if row.slot == "follow" else -1  # the y axis points down
        y = row.lane + side * (HALF_WIDTH + 0.02)
        points = [(x_nb, y), ((x_nb + x_ego) / 2, y + side * 0.75), (x_ego, y)]
        codes = [Curve.MOVETO, Curve.CURVE3, Curve.CURVE3]
    else:
        side = np.sign(row.lane - row.nb_lane)
        points = [(x_nb, row.nb_lane + side * HALF_WIDTH), (x_ego, row.lane - side * HALF_WIDTH)]
        codes = [Curve.MOVETO, Curve.LINETO]
    path = Curve(points, codes)
    look = STYLES[style]
    halo = FancyArrowPatch(path=path, arrowstyle="-", color="white",
                           linewidth=look["linewidth"] + 2.4, zorder=4, shrinkA=0, shrinkB=0)
    line = FancyArrowPatch(path=path, arrowstyle="-", color=look["color"], linestyle=look["linestyle"],
                           linewidth=look["linewidth"], zorder=5, shrinkA=0, shrinkB=0)
    head = FancyArrowPatch(path=path, arrowstyle="-|>", mutation_scale=17, color=look["color"],
                           linewidth=0.8, linestyle="-", zorder=5, shrinkA=0, shrinkB=0)
    head.set_linewidth(0.0)
    head.set_facecolor(look["color"])
    head.set_edgecolor(look["color"])
    for patch in (halo, line, head):
        ax.add_patch(patch)
    return [halo, line, head]


class Road:
    """Top view of the lanes."""

    def __init__(self, ax, lanes, norm, letters):
        self.ax, self.norm = ax, norm
        self.first, self.last = min(lanes), max(lanes)
        ax.set_ylim(self.last + 0.75, self.first - 0.75)
        ax.set_facecolor(ROAD)
        ax.set_yticks(range(self.first, self.last + 1))
        ax.tick_params(axis="y", length=0)
        for lane in range(self.first, self.last):
            ax.axhline(lane + 0.5, color="white", linewidth=1.6, linestyle=(0, (7, 5)), zorder=1)
        for side in ax.spines.values():
            side.set_visible(False)
        self.cars = PolyCollection([], zorder=2)
        ax.add_collection(self.cars)
        self.letters = letters
        self.text = {k: ax.text(0, 0, letter, ha="center", va="center", fontsize=10, fontweight="bold",
                                zorder=6, visible=False, clip_on=True)
                     for k, letter in letters.items()}
        self.extra = []

    def update(self, frame: pd.DataFrame, arrows: list):
        """Redraw the vehicles and arrows for one time."""
        for artist in self.extra:
            artist.remove()
        self.extra = []
        frame = frame[frame.lane.between(self.first, self.last)]
        verts = [[(c.x - c.length, c.lane - HALF_WIDTH), (c.x, c.lane - HALF_WIDTH),
                  (c.x, c.lane + HALF_WIDTH), (c.x - c.length, c.lane + HALF_WIDTH)]
                 for c in frame.itertuples()]
        self.cars.set_verts(verts)
        focus = frame.track.isin(list(self.letters)).to_numpy()
        self.cars.set_facecolor(SPEED_MAP(self.norm(frame.v.to_numpy() * KMH)))
        self.cars.set_edgecolor(np.where(focus, BLACK, "#5a6b7d"))
        self.cars.set_linewidth(np.where(focus, 2.6, 0.6))
        for track, text in self.text.items():
            here = frame[frame.track == track]
            text.set_visible(False)
            if len(here):
                c = here.iloc[0]
                middle = c.x - c.length / 2
                left, right = self.ax.get_xlim()
                if left < middle < right:
                    text.set_position((middle, c.lane))
                    text.set_color("white" if self.norm(c.v * KMH) < 0.55 else BLACK)
                    text.set_visible(True)
        for row, style in arrows:
            if row.lane in range(self.first, self.last + 1) and row.nb_lane in range(self.first, self.last + 1):
                self.extra += draw_arrow(self.ax, row, style)


def legend_row(fig, box, entries):
    """Draw a one-row legend."""
    ax = fig.add_axes(box)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    pixels = box[2] * fig.get_figwidth() * fig.dpi
    left = 0.0
    for kind, label, share in entries:
        width = 40 / pixels
        if kind in STYLES:
            look = STYLES[kind]
            ax.plot([left, left + width * 0.75], [0.5, 0.5], color=look["color"],
                    linestyle=look["linestyle"], linewidth=look["linewidth"])
            ax.plot(left + width * 0.82, 0.5, marker=">", color=look["color"], markersize=8)
        elif kind == "driver":
            ax.add_patch(Rectangle((left + width * 0.1, 0.2), width * 0.75, 0.6, facecolor="#35b779",
                                   edgecolor=BLACK, linewidth=2.4))
        else:
            ax.add_patch(Rectangle((left + width * 0.1, 0.2), width * 0.75, 0.6, facecolor="#35b779",
                                   edgecolor="#5a6b7d", linewidth=0.6))
        ax.text(left + width + 5 / pixels, 0.5, label, va="center", fontsize=11)
        left += share
    return ax


def save_gif(fig, update, frames: int, path: Path) -> None:
    """Render the frames and encode them with ffmpeg."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.canvas.draw()
    width, height = fig.canvas.get_width_height()
    command = ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgba",
               "-s", f"{width}x{height}", "-r", str(FPS), "-i", "-", "-filter_complex",
               "split[a][b];[a]palettegen=stats_mode=full[p];[b][p]paletteuse=dither=none:diff_mode=rectangle",
               "-loop", "0", str(path)]
    process = subprocess.Popen(command, stdin=subprocess.PIPE)
    for i in range(frames):
        update(i)
        fig.canvas.draw()
        process.stdin.write(bytes(fig.canvas.buffer_rgba()))
    process.stdin.close()
    if process.wait():
        raise RuntimeError("ffmpeg failed")
    plt.close(fig)
    size = path.stat().st_size
    note = "" if size < MAX_BYTES else "  (over the 8 MB limit)"
    print(f"{path}: {frames} frames, {frames / FPS:.1f} s, {size / 1e6:.2f} MB{note}")


def pass_shares(links: pd.DataFrame) -> str:
    """Share of passing windows per slot."""
    share = links.groupby("slot").passed.mean()
    return ",  ".join(f"{SLOT_NAMES[s]} {100 * share[s]:.1f}%" for s in SLOTS if s in share)


def figure_i80(paths: dict, out: Path, seconds: float = 36.0, span: float = 140.0):
    df = read_traffic(paths["data"], "test")
    links = check_links(pd.read_parquet(paths["links"]))
    unknown = set(links.track) - set(df.track)
    if unknown:
        raise ValueError(f"{len(unknown)} tracks of the link table are not in the test split")
    arrows = expand_links(df, links)
    t0, x0, focus = pick_clip(df, arrows, seconds, span)
    letters = {track: "ABC"[i] for i, track in enumerate(focus)}
    step = SPEEDUP * 1000 // FPS
    times = np.arange(t0, t0 + int(seconds * 1000), step)

    clip = df[df.t.between(t0, times[-1]) & df.x.between(x0 - 10, x0 + span + 30)]
    cars = dict(tuple(clip.groupby("t")))
    mine = arrows[arrows.track.isin(focus) & arrows.t.isin(times)]
    now = dict(tuple(mine.groupby("t")))
    top = float(np.ceil(df.v.quantile(0.98) * KMH / 10) * 10)
    norm = Normalize(0, top)

    fig = plt.figure(figsize=(11, 8), dpi=100)
    fig.text(0.02, 0.968, "Which neighbors add information about a driver's acceleration?",
             fontsize=17, fontweight="bold", va="center")
    fig.text(0.02, 0.934, "Arrows: neighbor passes the decoy test in this 20 s window. Simulation says "
             "one window is not enough to trust a single arrow.", fontsize=10.3, va="center",
             fontweight="bold")
    fig.text(0.02, 0.906, "NGSIM I-80, held-out period. Test: does the neighbor help predict acceleration, "
             "beyond car-following, more than a decoy?", fontsize=10.3, va="center")
    legend_row(fig, [0.02, 0.862, 0.96, 0.03], [
        ("lead2", "second leader", 0.17),
        ("follow", "follower (sentinel)", 0.21),
        ("other", "left, right or rear neighbor", 0.27),
        ("driver", "driver studied", 0.16),
        ("car", "no arrow: fails", 0.18)])

    road_ax = fig.add_axes([0.065, 0.50, 0.845, 0.31])
    road_ax.set_xlim(x0, x0 + span)
    road = Road(road_ax, range(int(df.lane.min()), int(df.lane.max()) + 1), norm, letters)
    road_ax.set_ylabel("lane")
    road_ax.set_xlabel("position along the road (m), traffic moves to the right", labelpad=5)
    clock = road_ax.text(1.0, 1.02, "", transform=road_ax.transAxes, ha="right", fontsize=11)
    road_ax.text(0.0, 1.02, f"Top view, {span:.0f} m section (lane width not to scale)",
                 transform=road_ax.transAxes, fontsize=11)
    counts = [fig.text(0.065 + 0.29 * i, 0.41, "", fontsize=11, va="center")
              for i in range(len(focus))]

    # lane where the first driver spends most time
    lane = int(clip.loc[clip.track == focus[0], "lane"].mode().iloc[0])
    margin = 20_000
    part = df[(df.lane == lane) & df.t.between(t0 - margin, times[-1] + margin)]
    ax = fig.add_axes([0.065, 0.105, 0.845, 0.26])
    ax.scatter((part.t - t0) / 1000, part.x, c=part.v * KMH, cmap=SPEED_MAP, norm=norm, s=2.5,
               linewidths=0, rasterized=True)
    ax.add_patch(Rectangle((0, x0), seconds, span, fill=False, edgecolor=BLACK, linewidth=1.2,
                           linestyle=(0, (4, 3))))
    for track in focus:
        path = part[part.track == track].sort_values("t")
        if len(path) < 20:
            continue
        # gaps where the driver is in another lane
        time = (path.t - t0) / 1000
        y = path.x.where(path.t.diff().fillna(STEP) <= STEP)
        ax.plot(time, y, color=BLACK, linewidth=1.8,
                path_effects=[Stroke(linewidth=4.5, foreground="white"), Normal()])
        inside = path[path.t.between(t0, times[-1])]
        if len(inside):
            c = inside.iloc[len(inside) // 2]
            ax.text((c.t - t0) / 1000, c.x, letters[track], fontsize=10, fontweight="bold", ha="center",
                    va="center", bbox=dict(boxstyle="circle,pad=0.2", fc="white", ec=BLACK, lw=1.5))
    cursor = ax.axvline(0, color=BLACK, linewidth=1.8)
    ax.set_xlim(-margin / 1000, seconds + margin / 1000)
    ax.set_ylim(part.x.min(), part.x.max())
    ax.set_xlabel("time (s)", labelpad=2)
    ax.set_ylabel("position (m)")
    ax.set_title(f"Space-time diagram of lane {lane} (dark = slow). "
                 "Dashed box: time span and road section shown above.", fontsize=11, loc="left")
    bar = fig.add_axes([0.93, 0.105, 0.015, 0.725])
    fig.colorbar(ScalarMappable(norm, SPEED_MAP), cax=bar, label="speed (km/h)", extend="max")
    fig.text(0.02, 0.034, f"Windows passing, all test data:  {pass_shares(links)}.", fontsize=10,
             fontweight="bold")
    fig.text(0.02, 0.01, "Hard decoys pass about 5% (by construction). Clip chosen for its speed changes "
             "only. Passing is predictive, not proof of cause.", fontsize=9.5, color="#333333")

    def update(i):
        t = times[i]
        frame = cars.get(t, clip.iloc[:0])
        rows = now.get(t, mine.iloc[:0])
        visible = rows[rows.passed.astype(bool) & rows.nb_x.notna()
                       & rows.x.between(x0, x0 + span) & rows.nb_x.between(x0, x0 + span + 3)]
        road.update(frame, [(r, r.slot if r.slot in STYLES else "other") for r in visible.itertuples()])
        for text, track in zip(counts, focus):
            here = rows[(rows.track == track) & rows.nb_x.notna()]
            on_road = ((frame.track == track) & frame.x.between(x0, x0 + span)).any()
            if not on_road:
                message = "outside the section"
            elif not len(here):
                message = "no scored window"
            else:
                message = f"{int(here.passed.sum())} of {len(here)} neighbors pass"
            text.set_text(f"{letters[track]}:  {message}")
        seconds_now = (t - t0) / 1000
        clock.set_text(f"t = {seconds_now:4.1f} s   ({SPEEDUP}x speed)")
        cursor.set_xdata([seconds_now, seconds_now])

    save_gif(fig, update, len(times), out / "g1_i80_links.gif")


def close(a: pd.DataFrame, b: pd.DataFrame, limit: float) -> bool:
    """True if two drivers are never further apart than limit."""
    _, i, j = np.intersect1d(a.t.to_numpy(), b.t.to_numpy(), return_indices=True)
    return bool((np.abs(a.x.to_numpy()[i] - b.x.to_numpy()[j]) < limit).all())


def pick_sim_clip(tables: dict, arrows: dict, seconds: float, span: float) -> tuple:
    """Start time and drivers, chosen from the true links only."""
    length = int(seconds * 1000)
    true = {k: a[a.truth & a.nb_x.notna() & ((a.x - a.nb_x).abs() < span / 2 - 8)] for k, a in arrows.items()}
    begin = max(a.t.min() for a in arrows.values())
    end = min(a.t.max() for a in arrows.values())
    best = None
    for t0 in range(int(begin), max(int(end) - length, int(begin)) + 1, 8000):
        seen = {k: a[a.t.between(t0, t0 + length - STEP)] for k, a in true.items()}
        common = set(seen["low"].track) & set(seen["high"].track)
        if not common:
            continue
        counts = (seen["low"].groupby("track").size() + seen["high"].groupby("track").size()).dropna()
        order = [int(k) for k in counts[counts.index.isin(common)].sort_values(ascending=False, kind="stable").index[:50]]
        paths = {(k, track): df.loc[(df.track == track) & df.t.between(t0, t0 + length - STEP), ["t", "x", "lane"]]
                 for k, df in tables.items() for track in order}
        for anchor in order[:8]:
            group = [anchor]
            for track in order:
                if len(group) == 3:
                    break
                if track in group:
                    continue
                # fit in one view without crowding
                fits = all(
                    close(paths[k, track], paths[k, other], span - 45)
                    and separated(paths[k, track], [paths[k, other]])
                    for k in tables for other in group)
                if fits:
                    group.append(track)
            high = tables["high"]
            spread = high.v[high.t.between(t0, t0 + length - STEP) & high.track.isin(group)].std()
            value = counts.reindex(group).sum() * (1 + spread)
            if best is None or value > best[0]:
                best = (value, t0, group)
    if best is None:
        raise ValueError("no driver has a visible true link in both simulations")
    return best[1], best[2]


def tally(links: pd.DataFrame) -> str:
    """Precision and recall against the true links."""
    passed, real = links.passed.astype(bool), links.truth.astype(bool)
    hit = int((passed & real).sum())
    precision = hit / passed.sum() if passed.any() else np.nan
    recall = hit / real.sum() if real.any() else np.nan
    return (f"Precision {precision:.2f}  ({hit} of {int(passed.sum())} passing arrows are true)\n"
            f"Recall {recall:.2f}  ({hit} of {int(real.sum())} true links pass)")


def figure_sim(paths: dict, out: Path, seconds: float = 32.0, span: float = 110.0):
    links = check_links(sim_drops(paths, ROOT), extra=("excitation", "truth"))
    names = ("low", "high")
    if set(links.excitation) != set(names):
        raise ValueError("excitation must take the values 'low' and 'high'")
    links = links.assign(truth=links.truth.astype(bool))
    tables = {k: read_traffic(paths[f"sim_{k}"]) for k in names}
    arrows = {k: expand_links(tables[k], links[links.excitation == k]) for k in names}
    for a in arrows.values():
        a["truth"] = a.truth.astype(bool)
    t0, focus = pick_sim_clip(tables, arrows, seconds, span)
    letters = {track: "ABC"[i] for i, track in enumerate(focus)}
    step = SPEEDUP * 1000 // FPS
    times = np.arange(t0, t0 + int(seconds * 1000), step)

    mine = {k: a[a.track.isin(focus) & a.t.isin(times)] for k, a in arrows.items()}
    every = pd.concat([df.lane for df in tables.values()])
    lanes = range(int(every.min()), int(every.max()) + 1)
    speeds = {k: df[df.t.isin(times) & df.track.isin(focus)] for k, df in tables.items()}
    top = float(np.ceil(max(df.v.quantile(0.99) for df in tables.values()) * KMH / 10) * 10)
    norm = Normalize(0, top)

    fig = plt.figure(figsize=(12, 8), dpi=100)
    fig.text(0.015, 0.968, "Which true links pass the decoy test?", fontsize=17, fontweight="bold",
             va="center")
    fig.text(0.015, 0.932, "Simulated traffic, known graph. Same drivers, weak and strong speed changes. "
             "Lower panels: passing neighbors (20 s windows).", fontsize=11, va="center")
    legend_row(fig, [0.015, 0.882, 0.97, 0.03], [
        ("true", "true link", 0.14),
        ("hit", "passes, true link", 0.20),
        ("false", "passes, not a true link", 0.25),
        ("driver", "driver studied", 0.17),
        ("car", "no arrow: fails", 0.18)])

    lefts = {"low": 0.04, "high": 0.50}
    width = 0.42
    roads, cursors = {}, {}
    vmax = max(s.v.max() for s in speeds.values()) * KMH
    for name in names:
        left = lefts[name]
        fig.text(left + width / 2, 0.838, f"{name.capitalize()} excitation", ha="center",
                 fontsize=14, fontweight="bold")
        for row, (kind, bottom) in enumerate((("True links", 0.58), ("Passing the decoy test", 0.315))):
            ax = fig.add_axes([left, bottom, width, 0.215])
            ax.set_xlim(-span / 2, span / 2)
            roads[name, row] = Road(ax, lanes, norm, letters)
            ax.set_title(kind, fontsize=11, loc="left", pad=3)
            ax.set_xticks([-50, 0, 50])
            if row == 0:
                ax.set_xticklabels([])
            else:
                ax.set_xlabel("distance around the drivers (m)", fontsize=9.5, labelpad=1)
            if name == "low":
                ax.set_ylabel("lane")
        ax = fig.add_axes([left, 0.14, width, 0.09])
        for track in focus:
            path = speeds[name][speeds[name].track == track]
            ax.plot((path.t - t0) / 1000, path.v * KMH, color="#2b5c8a", linewidth=1.1)
        ax.set_xlim(0, seconds)
        ax.set_ylim(0, vmax * 1.08)
        ax.set_title("Speed of A, B, C (km/h)", fontsize=10, loc="left", pad=2)
        ax.tick_params(labelsize=9)
        ax.spines[["top", "right"]].set_visible(False)
        ax.set_xlabel("time (s)", fontsize=9.5, labelpad=0)
        cursors[name] = ax.axvline(0, color=BLACK, linewidth=1.6)
        fig.text(left, 0.045, "All 20 s windows of this run\n" + tally(links[links.excitation == name]),
                 fontsize=9.5, va="center", linespacing=1.5)
    bar = fig.add_axes([0.94, 0.315, 0.012, 0.48])
    fig.colorbar(ScalarMappable(norm, SPEED_MAP), cax=bar, label="speed (km/h)", extend="max")
    clock = fig.text(0.985, 0.968, "", ha="right", va="center", fontsize=11)

    grouped = {k: dict(tuple(df[df.t.isin(times)].groupby("t"))) for k, df in tables.items()}
    now = {k: dict(tuple(m.groupby("t"))) for k, m in mine.items()}

    def update(i):
        t = times[i]
        for name in names:
            frame = grouped[name][t]
            center = frame.loc[frame.track.isin(focus), "x"].mean()
            frame = frame.assign(x=frame.x - center)
            frame = frame[frame.x.between(-span / 2 - 10, span / 2 + 10)]
            rows = now[name].get(t, mine[name].iloc[:0])
            rows = rows[rows.nb_x.notna()].assign(x=lambda r: r.x - center, nb_x=lambda r: r.nb_x - center)
            true = [(r, "true") for r in rows[rows.truth].itertuples()]
            found = [(r, "hit" if r.truth else "false")
                     for r in rows[rows.passed.astype(bool)].itertuples()]
            roads[name, 0].update(frame, true)
            roads[name, 1].update(frame, found)
            cursors[name].set_xdata([(t - t0) / 1000] * 2)
        clock.set_text(f"t = {(t - t0) / 1000:4.1f} s   ({SPEEDUP}x speed)")

    save_gif(fig, update, len(times), out / "g2_sim_excitation.gif")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("figures", nargs="*", help="g1, g2 or both (default)")
    args = parser.parse_args(argv)
    figures = args.figures or ["g1", "g2"]
    if set(figures) - set(NEEDED):
        parser.error("figures are g1 and g2")
    paths = input_paths(ROOT)
    try:
        check_inputs(paths, figures)
    except FileNotFoundError as error:
        raise SystemExit(str(error))
    out = ROOT / "results" / "gifs"
    for name in figures:
        {"g1": figure_i80, "g2": figure_sim}[name](paths, out)


if __name__ == "__main__":
    main()
