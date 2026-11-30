"""GIF of drivers simulated with and without their own distance.

python -m wiw.viz_driver
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Rectangle

from wiw import metrics
from wiw.headway import TAU, Follower, Zero, offsets
from wiw.profiles import Part
from wiw.viz import FPS, ROAD, save_gif

ROOT = Path(__file__).resolve().parent.parent
SECONDS = 30
SPEEDUP = 2
HOLD = 2.0                 # s, last frame kept on screen
THIRDS = ("Short-distance driver", "Middle-distance driver", "Long-distance driver")
CARS = ("recorded", "shared", "own", "other")
SIMULATED = CARS[1:]
COLORS = {"recorded": "#111111", "shared": "#8c8c8c", "own": "#0072B2", "other": "#CC79A7"}
LABELS = {"recorded": "recorded car", "shared": "same law for everyone",
          "own": "own distance", "other": "another driver's distance"}
ROW_LABELS = dict(LABELS, other="another driver's")
SCORE_NAMES = {"shared": "shared law", "own": "offset, own", "other": "offset, same_lane"}
LEADER = "#E69F00"
WIDTH, HEIGHT = 900, 1062   # pixels


def load():
    """Test drivers, their 30 s windows and the three simulations."""
    tables = ROOT / "results" / "tables"
    table = pd.read_parquet(ROOT / "data" / "processed" / "i-80.parquet")
    part = Part(table, "test", Zero())
    saved = pd.read_csv(tables / "headway_params.csv", index_col=0)
    shared = saved.loc["shared", ["k1", "k2", "eta", "th"]].to_numpy(float)
    params = saved.loc["with offset", ["k1", "k2", "eta", "th"]].to_numpy(float)
    weight = float(saved.loc["with offset", "weight"])
    zero = np.zeros(len(part.tracks))
    used = {"shared": zero,
            "own": offsets(part, params, weight, "own"),
            "other": offsets(part, params, weight, "same_lane")}
    models = {"shared": Follower("shared", shared, part.tracks, used["shared"]),
              "own": Follower("own", params, part.tracks, used["own"]),
              "other": Follower("other", params, part.tracks, used["other"])}

    steps = SECONDS * 10
    starts, lengths = metrics.segments(part.df, part.rows, steps, steps)
    windows = metrics.prepare_windows(part.df, starts, lengths, TAU, ("lead",))
    runs = {name: metrics.rollout(m, part.df, starts, lengths) for name, m in models.items()}
    # calibration distance relative to the usual one at that speed
    kept = offsets(part, params, 1.0, "own")
    return part, windows, runs, used, kept


def choose(part, windows, runs, kept):
    """Median window of each third of drivers."""
    track = runs["own"]["track"]
    driver = np.searchsorted(part.tracks, track)
    count = windows["mask"][:, 1:].sum(axis=1)
    rmse = {m: np.sqrt((runs[m]["gap_error"] ** 2).sum(axis=1) / count) for m in SIMULATED}
    table = pd.DataFrame({"track": track, "driver": driver, "kept": kept[driver], **rmse})
    table["improvement"] = table["shared"] - table["own"]
    cuts = np.quantile(kept, [1 / 3, 2 / 3])
    table["third"] = np.searchsorted(cuts, table["kept"])
    chosen = []
    for third in range(3):
        group = table[table["third"] == third].sort_values("improvement", kind="stable")
        chosen.append(int(group.index[(len(group) - 1) // 2]))
    return chosen, table


def overall(table):
    """Overall 30 s test scores, checked against the runs."""
    scores = pd.read_csv(ROOT / "results" / "tables" / "headway_scores.csv")
    scores = scores[(scores["site"] == "test") & (scores["windows"] == "all")
                    & (scores["horizon_s"] == SECONDS) & (scores["metric"] == "gap")].set_index("model")
    rmse = {m: float(scores.loc[name, "rmse"]) for m, name in SCORE_NAMES.items()}
    first = scores.loc["shared law"]
    n_windows, n_drivers = int(first["n_windows"]), int(first["n_tracks"])
    crash = {m: float(scores.loc[name, "collision_share"]) for m, name in SCORE_NAMES.items()}
    if n_windows != len(table):
        raise ValueError("the windows do not match headway_scores.csv; run wiw.headway again")
    for m in SIMULATED:
        if abs(np.sqrt(np.mean(table[m] ** 2)) - rmse[m]) > 1e-3:
            raise ValueError("the simulations do not match headway_scores.csv; run wiw.headway again")
    return rmse, crash, n_windows, n_drivers


def collect(part, windows, runs, used, table, i):
    """Everything drawn for one window."""
    row = table.loc[i]
    recorded = windows["lead_s"][i]
    gaps = {"recorded": recorded}
    so_far = {}
    for m in SIMULATED:
        gaps[m] = recorded + windows["x"][i] - runs[m]["x"][i]
        squared = runs[m]["gap_error"][i] ** 2
        mean = np.cumsum(squared) / np.arange(1, len(squared) + 1)
        so_far[m] = np.append(0.0, np.sqrt(mean))
    rows = windows["rows"][i]
    length = part.df["length"].to_numpy(float)
    lead = part.df["lead_id"].to_numpy()[rows[0]]
    lead_length = part.df.loc[part.df["track"] == lead, "length"]
    return {"row": row, "gaps": gaps, "so_far": so_far, "length": length[rows[0]],
            "lead_length": float(lead_length.iloc[0]) if len(lead_length) else length[rows[0]],
            "applied": {m: used[m][int(row["driver"])] for m in SIMULATED}}


def signed(value):
    return f"{value:+.1f}".replace("-", "−")


def draw(panels, scores, table, out):
    rmse, crash, n_windows, n_drivers = scores
    fig = plt.figure(figsize=(WIDTH / 100, HEIGHT / 100), dpi=100)

    def axes(left, top, width, height):
        """Axes placed in pixels from the top left."""
        return fig.add_axes([left / WIDTH, 1 - (top + height) / HEIGHT, width / WIDTH, height / HEIGHT])

    def text(x, y, s, size=10.5, **kwargs):
        kwargs.setdefault("va", "center")
        return fig.text(x / WIDTH, 1 - y / HEIGHT, s, fontsize=size, **kwargs)

    text(16, 24, "Does a driver's own following distance help?", 17, fontweight="bold")
    clock = text(884, 24, "", 11.5, ha="right")
    text(16, 53, "A formula drives each simulated car for 30 s behind the same recorded leader "
         "(highway I-80, test data).", 11)
    text(16, 74, "Own distance: learned from that driver's first 20 s only. The 30 s shown here "
         "come later.", 11)
    text(16, 95, "Examples are median cases (see below), not the best ones. Closer to the black "
         "recorded car is better.", 11)

    reach = max(max(g.max() for g in p["gaps"].values()) + p["length"] for p in panels)
    ahead = max(p["lead_length"] for p in panels)
    reach = np.ceil((reach + 2) / 10) * 10
    top_error = max(max(s.max() for s in p["so_far"].values()) for p in panels)
    top_error = max(np.ceil(top_error * 1.08), 2)
    time = np.arange(SECONDS * 10) / 10

    moving = []
    for k, p in enumerate(panels):
        top = 118 + 232 * k
        fig.add_artist(plt.Line2D([16 / WIDTH, 884 / WIDTH], [1 - top / HEIGHT] * 2, color="#bbbbbb",
                                  linewidth=0.9, transform=fig.transFigure))
        value = p["row"]["kept"]
        side = "closer to" if value < 0 else "farther from"
        habit = (f"{abs(value):.1f} m {side} the leader than usual at that speed" if abs(value) >= 0.05
                 else "the usual distance to the leader at that speed")
        title = text(16, top + 20, THIRDS[k], 13, fontweight="bold")
        fig.canvas.draw()
        end = title.get_window_extent().x1
        text(end + 12, top + 21, f"first 20 s: {habit}", 10.5, color="#333333")
        text(609, top + 43, "average error\nso far", 9.5, ha="center", linespacing=1.15,
             color="#333333")

        road = axes(222, top + 60, 340, 132)
        road.set_xlim(-reach, ahead + 1)
        road.set_ylim(3.5, -0.5)
        road.set_yticks([])
        road.set_xticks(np.arange(-reach, 1, 10))
        road.set_xticklabels([f"{abs(t):.0f}" for t in road.get_xticks()])
        road.tick_params(axis="x", labelsize=9.5, length=3, labelbottom=k == 2)
        for spine in road.spines.values():
            spine.set_visible(False)
        for j, name in enumerate(CARS):
            road.add_patch(Rectangle((-reach, j - 0.42), reach + ahead + 1, 0.84, color=ROAD, zorder=0))
            label = ROW_LABELS[name]
            if name in ("own", "other"):
                label += f" ({signed(p['applied'][name])} m)"
            text(214, top + 60 + 33 * (j + 0.5), label, 10, ha="right", color=COLORS[name]
                 if name != "shared" else "#555555", fontweight="bold")
        road.add_patch(Rectangle((0, -0.42), p["lead_length"], 3.84, facecolor=LEADER, zorder=2))
        road.text(p["lead_length"] / 2, -0.55, "leader", ha="center", va="bottom", fontsize=10,
                  fontweight="bold")
        if k == 2:
            road.set_xlabel("distance behind the leader (m), traffic moves to the right", fontsize=9.5,
                            labelpad=2)

        cars = {}
        for j, name in enumerate(CARS):
            cars[name] = road.add_patch(Rectangle((0, j - 0.3), p["length"], 0.6,
                                                  facecolor=COLORS[name], zorder=3))
        # front of the recorded car
        mark = road.axvline(0, color=COLORS["recorded"], linewidth=1.2, linestyle=(0, (3, 2)), zorder=4)

        warnings = {name: road.text(-reach + 1, j, "", ha="left", va="center", fontsize=9.5,
                                    color="#b00020", fontweight="bold", zorder=5)
                    for j, name in enumerate(CARS) if name != "recorded"}

        numbers = {}
        for j, name in enumerate(CARS):
            if name != "recorded":
                numbers[name] = text(609, top + 60 + 33 * (j + 0.5), "", 12, ha="center",
                                     color=COLORS[name] if name != "shared" else "#555555",
                                     fontweight="bold")

        plot = axes(690, top + 60, 186, 132)
        plot.set_xlim(0, SECONDS)
        plot.set_ylim(0, top_error)
        plot.set_xticks([0, 10, 20, 30])
        plot.yaxis.set_major_locator(matplotlib.ticker.MaxNLocator(4, integer=True))
        plot.tick_params(labelsize=9.5, length=3, labelbottom=k == 2)
        plot.spines[["top", "right"]].set_visible(False)
        plot.set_title("same error over time (m)", fontsize=9.5, pad=5)
        if k == 2:
            plot.set_xlabel("time (s)", fontsize=9.5, labelpad=2)
        lines = {name: plot.plot([], [], color=COLORS[name], linewidth=2,
                                 linestyle=(0, (4, 1.5)) if name == "other" else "-")[0]
                 for name in SIMULATED}
        moving.append((p, cars, mark, numbers, lines, warnings))

    foot = 118 + 232 * 3 + 30
    fig.add_artist(Rectangle((10 / WIDTH, 1 - (HEIGHT - 6) / HEIGHT), 880 / WIDTH,
                             (HEIGHT - 6 - foot) / HEIGHT, facecolor="#f4f4f2", edgecolor="none",
                             transform=fig.transFigure, zorder=-1))
    text(22, foot + 17, f"All test data: {n_windows} windows of 30 s, {n_drivers} drivers. "
         "Distance error (root mean square), lower is better:", 11, fontweight="bold")
    for x, name in zip((22, 322, 570), SIMULATED):
        text(x, foot + 42, f"{LABELS[name]}: {rmse[name]:.2f} m", 11.5, fontweight="bold",
             color=COLORS[name] if name != "shared" else "#555555")
    better_shared = 100 * np.mean(table["own"] < table["shared"])
    better_other = 100 * np.mean(table["own"] < table["other"])
    text(22, foot + 66, f"The gain is an average: own distance is closer than the same law in only "
         f"{better_shared:.0f}% of windows,\nand closer than another driver's distance in "
         f"{better_other:.0f}%.", 10.5, va="top", linespacing=1.35)
    text(22, foot + 109, "Simulated car reaches the leader (a crash) in "
         + ", ".join(f"{100 * crash[m]:.0f}%" for m in SIMULATED)
         + " of windows (same law, own, another's).", 10.5, va="top")
    notes = (
        "Rule: drivers split in thirds by the distance kept in their first 20 s; in each third, the window",
        "with the median gain of own distance over the same law. Another driver: same lane, similar time.",
        "Brackets: metres added to the usual distance (half of what was measured). Error: root mean square.",
        "Own and another driver's use one formula; the formula for everyone was fitted separately.")
    text(22, foot + 134, "\n".join(notes), 9.5, va="top", linespacing=1.4, color="#333333")

    steps = SECONDS * 10
    step = SPEEDUP * 10 // FPS
    frames = list(range(0, steps, step))
    if frames[-1] != steps - 1:
        frames.append(steps - 1)
    frames += [steps - 1] * int(HOLD * FPS)

    def update(i):
        now = frames[i]
        for p, cars, mark, numbers, lines, warnings in moving:
            for name, car in cars.items():
                car.set_x(-p["gaps"][name][now] - p["length"])
            mark.set_xdata([-p["gaps"]["recorded"][now]] * 2)
            for name in SIMULATED:
                numbers[name].set_text(f"{p['so_far'][name][now]:.1f} m")
                lines[name].set_data(time[:now + 1], p["so_far"][name][:now + 1])
                hit = p["gaps"][name][now] <= 0
                warnings[name].set_text("hits the leader" if hit else "")
                cars[name].set_edgecolor("#b00020" if hit else "none")
                cars[name].set_linewidth(2.0 if hit else 0.0)
        shown = SECONDS if now == steps - 1 else time[now]
        clock.set_text(f"time {shown:4.1f} s of {SECONDS} s  ({SPEEDUP}x speed)")

    save_gif(fig, update, len(frames), out)


def main() -> None:
    part, windows, runs, used, kept = load()
    chosen, table = choose(part, windows, runs, kept)
    scores = overall(table)
    rmse = scores[0]
    panels = [collect(part, windows, runs, used, table, i) for i in chosen]
    print(f"thirds of kept distance (m): {np.quantile(kept, [1 / 3, 2 / 3]).round(2)}")
    for third, (i, p) in enumerate(zip(chosen, panels)):
        row, group = p["row"], table[table["third"] == third]
        print(f"{THIRDS[third]}: window {i}, track {int(row['track'])}, kept {row['kept']:+.2f} m, "
              f"{len(group)} windows from {group['track'].nunique()} drivers")
        print("  error (m): " + ", ".join(f"{m} {row[m]:.3f}" for m in SIMULATED)
              + f", improvement {row['improvement']:+.3f}")
        print("  offset applied (m): " + ", ".join(f"{m} {p['applied'][m]:+.2f}" for m in SIMULATED)
              + ", smallest gap (m): " + ", ".join(f"{m} {g.min():.2f}" for m, g in p["gaps"].items()))
        print(f"  in this third, own beats shared in {np.mean(group['own'] < group['shared']):.1%}, "
              f"beats other in {np.mean(group['own'] < group['other']):.1%}, pooled error: "
              + ", ".join(f"{m} {np.sqrt(np.mean(group[m] ** 2)):.3f}" for m in SIMULATED))
    print("all windows: " + ", ".join(f"{m} {v:.3f}" for m, v in rmse.items())
          + f"; own beats shared {np.mean(table['own'] < table['shared']):.1%}, "
          f"beats other {np.mean(table['own'] < table['other']):.1%}, "
          f"median improvement {table['improvement'].median():+.3f}")
    draw(panels, scores, table, ROOT / "results" / "gifs" / "g3_driver_distance.gif")


if __name__ == "__main__":
    main()
