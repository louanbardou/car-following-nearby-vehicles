"""What does each added group of terms bring to the linear model in closed loop?

    python -m wiw.second_leader
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from wiw import baselines, metrics

ROOT = Path(__file__).resolve().parent.parent
TAU = 1.0  # s, delay chosen on validation
STEPS = {"past": [], "leader curves": ["lead"], "second leader": ["lead", "lead2"],
         "right leader": ["lead", "lead2", "right_lead"]}


def plot(tables) -> None:
    sites = {"i-80": "I-80", "us-101": "US-101"}
    panels = (("rmse", "distance error (m)", 1), ("collision_share", "runs with a collision (%)", 100))
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.4))
    for ax, (column, title, scale) in zip(axes, panels):
        for k, (model, label, color) in enumerate((("leader curves", "without the second car", "#999999"),
                                                   ("second leader", "with the second car", "#0072B2"))):
            values = []
            for site in sites:
                t = pd.read_csv(tables / f"second_leader_{site}.csv")
                values.append(scale * t[(t["metric"] == "gap_sim") & (t["model"] == model)][column].iloc[0])
            x = [i + (k - 0.5) * 0.38 for i in range(len(sites))]
            ax.bar_label(ax.bar(x, values, 0.38, color=color, label=label),
                         fmt="%.2f" if scale == 1 else "%.1f", fontsize=9)
        ax.set_xticks(range(len(sites)), list(sites.values()))
        ax.set_title(title, fontsize=11)
        ax.margins(y=0.15)
        ax.spines[["top", "right"]].set_visible(False)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncols=2, frameon=False)
    fig.tight_layout(rect=(0, 0.09, 1, 1))
    fig.savefig(ROOT / "results" / "figures" / "second_leader.png", dpi=160)


def main() -> None:
    data = ROOT / "data" / "processed"
    tables = ROOT / "results" / "tables"
    i80 = baselines.load(data / "i-80.parquet")
    train = metrics.eligible(i80) & (i80["split"] == "train").to_numpy()
    gram = baselines.track_grams(i80, train, TAU).sum(axis=0)
    models = [baselines.fit_linear(name, gram, groups, TAU) for name, groups in STEPS.items()]
    for site, split in (("i-80", "test"), ("us-101", "external")):
        df = i80 if site == "i-80" else baselines.load(data / f"{site}.parquet")
        rows = metrics.eligible(df) & (df["split"] == split).to_numpy()
        scores, diff = metrics.evaluate(models, df, rows)
        scores.to_csv(tables / f"second_leader_{site}.csv", index=False)
        diff.to_csv(tables / f"second_leader_{site}_differences.csv", index=False)
        print(site)
        print(scores[["metric", "model", "rmse", "lo", "hi", "collision_share"]].round(4).to_string(index=False))
        pair = diff[(diff["model_a"] == "leader curves") & (diff["model_b"] == "second leader")]
        print(pair[["metric", "diff", "lo", "hi"]].round(4).to_string(index=False), flush=True)
    plot(tables)


if __name__ == "__main__":
    main()
