"""Summary figure of the main results. Run after model and identify.

    python -m wiw.figures
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
SLOTS = {"lead2": "second\nleader", "follow": "follower", "left_lead": "left\nleader",
         "right_lead": "right\nleader", "adj_rear": "adjacent\nrear"}
BLUE, ORANGE, GREY = "#0072B2", "#E69F00", "#999999"


def real_shares() -> pd.DataFrame:
    """Share of 20 s windows passing the decoy test, I-80 test period."""
    s = pd.read_csv(ROOT / "results" / "tables" / "slot_support.csv")
    s = s[(s["site"] == "i-80") & (s["split"] == "test")]
    return s.groupby(["slot", "ego_history"])["share"].mean().unstack()


def simulated_shares() -> pd.DataFrame:
    """Same share in simulation, by whether the link exists."""
    files = sorted((ROOT / "runs" / "sweep" / "full").glob("[!.]*.parquet"))
    d = pd.concat(pd.read_parquet(f, columns=["slot", "truth", "supported", "window_s"]) for f in files)
    d = d[d["window_s"] == 20]
    return d.groupby(["slot", "truth"])["supported"].mean().unstack()


def bars(ax, table, columns, labels, colors, slots):
    width = 0.38
    for k, (column, label, color) in enumerate(zip(columns, labels, colors)):
        values = [100 * table.loc[s, column] for s in slots]
        x = [i + (k - 0.5) * width for i in range(len(slots))]
        ax.bar(x, values, width, label=label, color=color)
        for xi, value in zip(x, values):
            ax.text(xi, value + 1, f"{value:.0f}", ha="center", fontsize=8)
    ax.set_xticks(range(len(slots)), [SLOTS[s] for s in slots])
    ax.set_ylim(0, 85)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, fontsize=9)


def main() -> None:
    real, sim = real_shares(), simulated_shares()
    real.round(4).to_csv(ROOT / "results" / "tables" / "summary_real.csv")
    sim.round(4).to_csv(ROOT / "results" / "tables" / "summary_sim.csv")

    fig, (left, right) = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
    bars(left, real, [False, True], ["without past terms", "with past terms"], [GREY, BLUE], list(SLOTS))
    level = 100 * real.loc["decoy_hard_all", True]
    worst = 100 * max(real.loc[f"decoy_hard{i}", True] for i in (1, 2, 3))
    left.axhline(level, color="k", lw=0.9, ls="--", label="all hard decoys")
    left.axhline(worst, color="k", lw=0.9, ls=":", label="highest single decoy")
    left.legend(frameon=False, fontsize=9)
    left.set_title("I-80 test period")
    left.set_ylabel("20 s windows passing the decoy test (%)")
    linked = [s for s in ("lead2", "left_lead", "right_lead") if s in sim.index]
    bars(right, sim, [False, True], ["no link in the simulator", "true link"], [GREY, ORANGE], linked)
    right.set_title("Simulation, where the answer is known")
    fig.tight_layout()
    fig.savefig(ROOT / "results" / "figures" / "summary.png", dpi=160)
    print(real.round(3).to_string())
    print(sim.round(3).to_string())


if __name__ == "__main__":
    main()
