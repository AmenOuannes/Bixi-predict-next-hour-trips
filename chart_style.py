"""Shared matplotlib style for charts that must stay readable on a printed poster."""

import matplotlib.pyplot as plt

POSTER = {
    "font.size": 16,
    "axes.titlesize": 20,
    "axes.titleweight": "bold",
    "axes.labelsize": 17,
    "xtick.labelsize": 15,
    "ytick.labelsize": 15,
    "legend.fontsize": 14,
    "legend.title_fontsize": 15,
    "figure.titlesize": 21,
    "figure.titleweight": "bold",
    "lines.linewidth": 2.4,
    "lines.markersize": 8,
    "axes.linewidth": 1.2,
    "savefig.bbox": "tight",
    "svg.fonttype": "none",  # keep text as text in SVG so it can still be edited on the poster
}
PNG_DPI = 300


def use_poster_style() -> None:
    plt.rcParams.update(POSTER)
