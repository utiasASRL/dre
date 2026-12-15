#!/usr/bin/env python3
"""Plot the convergence of a Dr-BA run.

Usage: plot_cost_history.py <folder with cost_history.csv> [output.png]
Writes <folder>/cost_history.png by default.
"""

import csv
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ACCEPTED = "#257de0"
REJECTED = "#f47230"
TEXT = "#666666"


def load_cost_history(path):
    with open(path) as f:
        rows = list(csv.DictReader(f))

    def column(name):
        return np.array([float(r[name]) if r[name] else np.nan for r in rows])

    return {"evaluation": column("evaluation"), "cost": column("cost"),
            "accepted": column("accepted").astype(bool), "step_norm": column("step_norm")}


def plot_cost_history(run_dir, out_path=None):
    h = load_cost_history(os.path.join(run_dir, "cost_history.csv"))
    ok = h["accepted"]

    fig, (ax_cost, ax_step) = plt.subplots(2, 1, figsize=(7, 6), sharex=True,
                                           gridspec_kw={"height_ratios": [2, 1]})
    for ax, key in ((ax_cost, "cost"), (ax_step, "step_norm")):
        ax.plot(h["evaluation"][ok], h[key][ok], color=ACCEPTED, linewidth=2, marker="o",
                markersize=5, label="Accepted")
        ax.plot(h["evaluation"][~ok], h[key][~ok], linestyle="none", color=REJECTED,
                marker="x", markersize=8, markeredgewidth=2, label="Rejected")
        ax.grid(True, color="#e5e5e5", linewidth=0.8)
        ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        ax.tick_params(colors=TEXT)

    ax_step.set_yscale("log")
    ax_cost.set_ylabel("Cost")
    ax_step.set_ylabel("Step norm")
    ax_step.set_xlabel("Cost evaluation")
    ax_step.xaxis.get_major_locator().set_params(integer=True)
    ax_cost.legend(loc="upper right", frameon=False)

    accepted = h["cost"][ok]
    if len(accepted) > 1:
        change = 100.0 * (accepted.min() - accepted[0]) / accepted[0]
        ax_cost.set_title(f"Dr-BA convergence: best cost {change:+.2f}% from the start", loc="left")

    out_path = out_path or os.path.join(run_dir, "cost_history.png")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"Saved {out_path}")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    plot_cost_history(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else None)
