#!/usr/bin/env python3
"""Compare the four R2.M5 policies at the Campus 10-keyframe operating point."""
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from plot_frame_choices import LABELS, SERIES
from plot_ieee_vpr import STYLE

ROOT = Path("output/frame_choice_ablation/pose_graphs/lm")


def main(directory=ROOT, recall_limits=(32, 43), recall_ticks=(32, 35, 38, 41)):
    with (directory/"summary.csv").open() as src:
        rows = {r["policy"]: r for r in csv.DictReader(src)
                if r["protocol"] == "fixed" and int(r["n_seq"]) == 10 and r["policy"] in SERIES}
    assert set(rows) == set(SERIES) and all(float(r["threshold"]) == 0.8 for r in rows.values())
    plt.rcParams.update(STYLE)
    fig, axes = plt.subplots(1, 3, figsize=(6.5, 1.55), sharey=True)
    fig.subplots_adjust(left=0.09, right=0.97, top=0.815, bottom=0.165, wspace=0.145)
    specs = [
        ("pnp_inlier_recall", "Verified recall (%)", recall_limits, recall_ticks, 2),
        ("total_mb", "Estimated LCD traffic (MB)", (30, 77), [30, 40, 50, 60, 70], 2),
        ("ate_m", "Joint ATE (m)", (11.30, 12.60), [11.4, 11.7, 12.0, 12.3, 12.6], 3),
    ]
    for ax, (field, title, lim, ticks, digits) in zip(axes, specs):
        ax.set_title(title, pad=5)
        ax.set(xlim=lim, xticks=ticks, ylim=(len(SERIES)-0.5, -0.5))
        ax.set_yticks(range(len(SERIES)), labels=list(LABELS.values()))
        ax.tick_params(axis="y", length=0, pad=5)
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.set_axisbelow(True)
        ax.grid(axis="x", color="#dddddd", lw=.45)
        baseline = list(SERIES).index("Argmax")
        ax.axhspan(baseline-.48, baseline+.48, facecolor="#eaf4fa", zorder=-1)
        for i, (policy, (color, marker, _)) in enumerate(SERIES.items()):
            value = float(rows[policy][field])
            right = value > lim[0] + 0.72*(lim[1]-lim[0])
            ax.plot(value, i, marker=marker, markersize=5.4, color=color,
                    markeredgewidth=1.3 if marker == "+" else .7)
            ax.annotate(f"{value:.{digits}f}", (value, i), ha="right" if right else "left", va="center",
                        xytext=(-6 if right else 6, 0), textcoords="offset points",
                        fontsize=8.8, color="#202020", weight="bold" if policy == "Argmax" else "normal")
    axes[0].get_yticklabels()[baseline].set_weight("bold")
    for ext in ("pdf", "png"):
        fig.savefig(directory/f"operating_point.{ext}", dpi=300,
                    metadata={"CreationDate": None} if ext == "pdf" else None)
    plt.close(fig)


if __name__ == "__main__":
    main()
