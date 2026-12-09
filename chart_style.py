"""Shared matplotlib style for charts that must stay readable on a printed poster.

Font sizes follow the team's request: 16 pt text, 18 pt titles, 16 pt axis labels,
14 pt ticks and legends.
"""

import matplotlib.pyplot as plt

POSTER = {
    "font.size": 16,
    "axes.titlesize": 18,
    "axes.titleweight": "bold",
    "axes.labelsize": 16,
    "xtick.labelsize": 14,
    "ytick.labelsize": 14,
    "legend.fontsize": 14,
    "legend.title_fontsize": 14,
    "figure.titlesize": 19,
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
