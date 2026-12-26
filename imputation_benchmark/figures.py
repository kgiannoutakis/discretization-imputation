"""Generate Figures 3 and 4 from the numerical experiment summaries."""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

COLORS = {"Uniform": "#0072B2", "Quantile": "#D55E00", "OSQ": "#009E73"}
MAIN_BINS = [2, 5, 10, 20, 50]
BOUNDARY_BINS = [2, 5, 9, 10, 11, 20, 50]


def save_figure(fig, folder, name):
    fig.tight_layout()
    fig.savefig(folder / f"{name}.pdf", bbox_inches="tight")
    fig.savefig(folder / f"{name}.png", dpi=180, bbox_inches="tight")
    plt.close(fig)


def series_by_bin(frame, bins):
    """Align NRMSE values to the nominal bin counts."""
    values = frame.set_index("n_bins")["nrmse"]
    if not values.index.is_unique:
        raise ValueError("Duplicate bin counts in a figure series.")
    result = values.reindex(bins)
    if result.isna().any() or not np.isfinite(result.to_numpy()).all():
        raise ValueError("Incomplete or non-finite figure series.")
    return result.to_numpy()


def constant_reference(frame, stage):
    a = frame.loc[frame.stage.eq(stage), "nrmse"]
    if len(a) != 1 or not np.isfinite(a.iloc[0]):
        raise ValueError(f"Expected one finite {stage} reference value.")
    return float(a.iloc[0])


def granularity_data(data):
    g = pd.read_csv(data / "granularity.csv")
    cont = pd.read_csv(data / "main_overall.csv")
    clip = pd.read_csv(data / "clipping_summary.csv")
    values = {"category": MAIN_BINS}
    for order, stage in (("Pre", "ordinal_pre"), ("Post", "post")):
        for strategy in COLORS:
            rows = g[g.stage.eq(stage) & g.strategy.eq(strategy.lower())]
            values[f"{order} {strategy}"] = series_by_bin(rows, MAIN_BINS)
    values["Continuous"] = constant_reference(cont, "continuous")
    clip_obs = clip.loc[clip.stage.eq("clip_obs"), "nrmse"]
    if len(clip_obs) != 8 or not np.isfinite(clip_obs.to_numpy()).all():
        raise ValueError("Expected Clip-Obs results for all eight imputation methods.")
    values["Clip-Obs"] = float(clip_obs.mean())
    return pd.DataFrame(values)


def boundary_data(data):
    b = pd.read_csv(data / "boundary_summary.csv")
    values = {"category": BOUNDARY_BINS}
    for label, stage in (
        ("Post-Right", "right"),
        ("Post-Left", "left"),
        ("Post-Nearest", "nearest"),
        ("Clip-Rep", "clip_rep"),
    ):
        values[label] = series_by_bin(b[b.stage.eq(stage)], BOUNDARY_BINS)
    values["Continuous"] = constant_reference(b, "continuous")
    values["Continuous Mean"] = constant_reference(b, "mean")
    return pd.DataFrame(values)


def generate(work):
    folder = work / "figures"
    folder.mkdir(parents=True, exist_ok=True)
    data = work / "analysis"
    g = granularity_data(data)
    b = boundary_data(data)

    with plt.rc_context({
        "font.size": 9,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "pdf.fonttype": 42,
        "axes.labelsize": 10,
        "legend.fontsize": 8,
    }):
        x = np.arange(len(g))
        fig, ax = plt.subplots(figsize=(7, 3.8))
        for order in ("Pre", "Post"):
            for strategy, color in COLORS.items():
                label = f"{order} {strategy}"
                ax.plot(x, g[label], label=label, color=color,
                        ls="-" if order == "Pre" else "--",
                        marker="o" if order == "Pre" else "s", ms=4, lw=1.5)
        ax.axhline(g.Continuous.iloc[0], color="#444444", ls=":",
                   label="Continuous", lw=1.4)
        ax.axhline(g["Clip-Obs"].iloc[0], color="#7B3294", ls="-.",
                   label="Clip-Obs", lw=1.5)
        ax.set(xticks=x, xticklabels=g.category,
               xlabel="Nominal bin count $K$", ylabel="Mean NRMSE")
        ax.legend(ncol=4, loc="upper center", bbox_to_anchor=(.5, 1.22),
                  frameon=False)
        ax.grid(axis="y", alpha=.18)
        g.to_csv(folder / "f03_granularity.csv", index=False)
        save_figure(fig, folder, "f03_granularity")

        x = np.arange(len(b))
        fig, ax = plt.subplots(figsize=(7, 3.9))
        for label, color, marker, ls in (
            ("Post-Right", "#0072B2", "o", "-"),
            ("Post-Left", "#D55E00", "s", "-"),
            ("Post-Nearest", "#7B3294", "^", "-"),
            ("Clip-Rep", "#009E73", "D", "--"),
        ):
            ax.plot(x, b[label], label=label, color=color, marker=marker,
                    ms=4, lw=1.5, ls=ls)
        ax.axhline(b.Continuous.iloc[0], color="#444444", ls=":",
                   label="Continuous Median")
        ax.axhline(b["Continuous Mean"].iloc[0], color="#111111", ls="-.",
                   label="Continuous Mean")
        ax.set(xticks=x, xticklabels=b.category,
               xlabel="Nominal bin count $K$", ylabel="Mean NRMSE")
        ax.grid(axis="y", alpha=.18)
        ax.legend(ncol=3, loc="upper center", bbox_to_anchor=(.5, 1.20),
                  frameon=False)
        b.to_csv(folder / "f05_median_ties.csv", index=False)
        save_figure(fig, folder, "f05_median_ties")

    print(f"Figures and plotted values written to {folder}")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--work", type=Path, default=Path("work"))
    generate(p.parse_args().work)
