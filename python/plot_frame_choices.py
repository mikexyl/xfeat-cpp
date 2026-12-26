#!/usr/bin/env python3
"""Plot the R2.M5 frame ablation on the same axes as the Campus communication comparison."""
from collections import defaultdict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from eval_frame_choices import ANGLE, LENGTHS, OUT, OP, TAU
from plot_ieee_vpr import GUIDE, STYLE, communication_axes, draw, grid, legend, save_plot
from score_communication_inliers import read_csv


# Each replay key maps to the colour, marker and display name shared with the ATE figure.
SERIES = {
    "Last": ("#4F4F4F", "+", "Last"),
    "Middle": ("#C95500", "s", "Middle"),
    "Argmax": ("#0072B2", "o", "Argmax"),
    "Top-2 select": ("#00865D", "D", "Top2"),
}
LABELS = {key: label for key, (_, _, label) in SERIES.items()}


def main(directory=OUT, *, tau=TAU, pair_based=False):
    data = defaultdict(list)
    for r in read_csv(directory / "curves.csv"):
        if r["policy"] in SERIES:
            data[int(r["n_seq"]), LABELS[r["policy"]]].append(
                (float(r["threshold"]), float(r["total_mb"]), float(r["pnp_inlier_recall"])))

    methods = {label: (color, symbol) for color, symbol, label in SERIES.values()}
    with plt.rc_context(STYLE):
        fig, axes = grid(LENGTHS, pr=False, column=False)
        row = axes[0]
        measure = "Pair recall" if pair_based else "Recall"
        row[0].set_ylabel(f"{measure}, ±{tau:g} s (%)", labelpad=2)
        communication_axes(row, column=False, tau=tau)
        if pair_based:
            ticks = [0, 20, 40, 60] if tau == 5 else [0, 2, 4, 6, 8]
            row[0].set(ylim=(-1, 65) if tau == 5 else (-0.16, 9), yticks=ticks)
            for ax in row:
                for line in list(ax.lines):
                    if line.get_transform() == ax.get_yaxis_transform():
                        line.remove()
                for y in ticks[1:]:
                    ax.axhline(y, **GUIDE)
        for n, ax in zip(LENGTHS, row):
            for label in methods:
                curve = sorted(data[n, label], reverse=True)
                if len(curve) != 60 or len({t for t, _, _ in curve}) != 60:
                    raise ValueError(f"Incomplete sweep for {n}, {label}")
                _, x, y = zip(*curve)
                point, = [(m, r) for t, m, r in curve if t == OP]
                if not (ax.get_xlim()[0] < min(x) <= max(x) < ax.get_xlim()[1] and
                        ax.get_ylim()[0] < min(y) <= max(y) < ax.get_ylim()[1]):
                    raise ValueError(f"Axis limits clip data for {n}, {label}")
                draw(ax, label, x, y, point, methods=methods)
        legend(fig, pr=False, column=False, rotation_limit=ANGLE, methods=methods, verified_only=True)
        save_plot(fig, directory / "frame_choices")


if __name__ == "__main__":
    main()
