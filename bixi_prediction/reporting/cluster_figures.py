#!/usr/bin/env python3
"""The 4 charts of the frozen-LSTM + clusters + rules pipeline, written to assets/clusters/.

Reads the saved LSTM, the saved cluster model and results/clusters/verification.json.
Nothing is trained or refitted. The test split was already viewed, so charts are descriptive.

Usage:
    python make-cluster-figures.py [--png]
"""

import argparse
import json
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

from bixi_prediction.paths import ROOT
from bixi_prediction.availability.rules import predict_availability
from bixi_prediction.reporting.style import use_poster_style
from bixi_prediction.data.flow_inputs import load_hourly, split_inputs, windows
from bixi_prediction.models.frozen import load_frozen_model
from bixi_prediction.availability.clusters import CHUNK, MODEL_FILE, OUTPUT_DIR, cluster_features

GROUP_ORDER = ("possibly_empty", "uncertain", "likely_available")
GROUP_COLORS = {"possibly_empty": "#d1495b", "uncertain": "#b0b0b0", "likely_available": "#2a9d8f"}
GROUP_LABELS = {"possibly_empty": "Possibly empty (no bike)", "uncertain": "Uncertain (yes, flagged)",
                "likely_available": "Likely available (bike)"}


def save(figure, path, png):
    figure.tight_layout()
    figure.savefig(path.with_suffix(".svg"), format="svg")
    if png:
        figure.savefig(path.with_suffix(".png"), dpi=300)
    plt.close(figure)
    print("wrote", path.with_suffix(".svg").relative_to(ROOT))


def test_run(hourly, frozen, model):
    """Samples, cluster features and availability results of the whole test split."""
    samples = split_inputs(hourly, "test")
    features = []
    for start in range(0, len(samples.y), CHUNK):
        part = slice(start, start + CHUNK)
        window = windows(hourly, samples.hour_index[part], samples.station_index[part])
        context = samples.context[part]
        features.append(cluster_features(window, frozen.predict(window, context), context[:, 0]))
    features = np.concatenate(features)
    return samples, features, predict_availability(model, features)


def plot_architecture(out, png):
    # 10,5 po de large pour 13 unites d'axe : le schema est moins reduit
    # sur l'affiche, donc son texte interne reste lisible une fois imprime.
    figure, axis = plt.subplots(figsize=(10.5, 4.8))
    axis.set_xlim(0, 13)
    axis.set_ylim(0, 4.8)
    axis.axis("off")
    boxes = [
        (0.07, "Inputs\n(known at request time)", "Last 24 h of arrivals\nand departures\n+ calendar\n+ forecast weather", "#e8eef7"),
        (3.37, "LSTM flow model", "B_prevision, seed 2\n32 hidden units\n→ expected arrivals\nand departures", "#fde8d0"),
        (6.67, "Station-hour clusters\n(unsupervised, k-means)", "8 features: predicted flows,\nnet flow 3 h / 24 h,\nactivity, hour of day\n→ 4 clusters", "#e6f2e1"),
        (9.97, "Rules on cluster centers", "Sustained net departures → no\nSustained net arrivals → yes\nOtherwise → yes,\nwith an uncertain flag", "#f6e3e6"),
    ]
    for x, title, body, color in boxes:
        axis.add_patch(FancyBboxPatch((x, 1.2), 2.9, 2.6, boxstyle="round,pad=0.05", fc=color, ec="0.3"))
        axis.text(x + 1.45, 3.45, title, ha="center", va="center", fontsize=10.5, fontweight="bold")
        axis.text(x + 1.45, 2.25, body, ha="center", va="center", fontsize=10)
    for x in (3.02, 6.32, 9.62):
        axis.add_patch(FancyArrowPatch((x, 2.5), (x + 0.30, 2.5), arrowstyle="-|>", mutation_scale=13, color="0.3"))
    axis.text(6.5, 0.55, "Output: bike likely available in the next hour, yes / no, + uncertain flag\n"
              "No bike-count observation exists, so groups are hypotheses and accuracy cannot be measured.",
              ha="center", va="center", fontsize=10, style="italic")
    axis.set_title("Final architecture: LSTM predicts flows, clusters and rules decide availability", fontsize=14)
    save(figure, out / "pipeline-architecture", png)


def plot_scatter(features, results, model, out, png):
    """One panel per group, so the large uncertain group is not hidden by the other two."""
    names = list(model["feature_names"])
    rng = np.random.default_rng(0)
    rows = rng.choice(len(features), 40_000, replace=False)
    x, y = features[rows, names.index("flux_net_24h")], features[rows, names.index("pred_flux_net")]
    groups = results.groupe.to_numpy()[rows]
    figure, axes = plt.subplots(1, 3, figsize=(15, 5.2), sharex=True, sharey=True)
    for axis, group in zip(axes, GROUP_ORDER):
        mask = groups == group
        axis.scatter(x[mask], y[mask], s=3, alpha=0.3, color=GROUP_COLORS[group])
        axis.axhline(0, color="0.4", linewidth=0.6)
        axis.axvline(0, color="0.4", linewidth=0.6)
        axis.set_title(f"{GROUP_LABELS[group]}\n{mask.mean() * 100:.1f}% of sampled rows", fontsize=10)
        axis.set_xlabel("Observed net flow, last 24 h (signed log)")
        axis.grid(alpha=0.2)
    axes[0].set_ylabel("LSTM-predicted net flow, next hour (signed log)")
    figure.suptitle("Test station-hours (40,000 sampled); net flow > 0 means bikes leave")
    save(figure, out / "cluster-scatter", png)


def plot_separation(report, out, png):
    """Label-free check: the groups should separate the actual next-hour net flow."""
    splits = list(report["splits"])
    figure, axis = plt.subplots(figsize=(8, 5))
    width = 0.26
    for index, group in enumerate(GROUP_ORDER):
        values = [report["splits"][s]["actual_next_hour_net_flow_by_group"][group]["mean"] for s in splits]
        bars = axis.bar(np.arange(len(splits)) + (index - 1) * width, values, width,
                        color=GROUP_COLORS[group], label=GROUP_LABELS[group])
        for bar, value in zip(bars, values):
            axis.annotate(f"{value:+.2f}", (bar.get_x() + bar.get_width() / 2, value),
                          xytext=(0, 3 if value >= 0 else -11), textcoords="offset points", ha="center", fontsize=8)
    axis.axhline(0, color="0.4", linewidth=0.6)
    axis.set_xticks(range(len(splits)), splits)
    axis.set_ylabel("Mean actual net flow of the next hour\n(departures − arrivals, trips)")
    axis.set_title("Groups separate the real next-hour net flow (positive = bikes leave)")
    axis.legend(loc="upper center", bbox_to_anchor=(0.5, -0.08), ncol=3, fontsize=8)
    axis.grid(axis="y", alpha=0.25)
    save(figure, out / "group-separation", png)


def plot_by_hour(samples, results, out, png):
    hour = samples.context[:, 0].astype(int)
    table = pd.crosstab(hour, results.groupe.to_numpy(), normalize="index") * 100
    figure, axis = plt.subplots(figsize=(11, 5))
    axis.stackplot(table.index, [table[g] for g in GROUP_ORDER], colors=[GROUP_COLORS[g] for g in GROUP_ORDER],
                   labels=[GROUP_LABELS[g] for g in GROUP_ORDER])
    axis.set_xlim(0, 23)
    axis.set_xticks(range(0, 24, 2))
    axis.set_xlabel("Hour of the predicted trip (local time)")
    axis.set_ylabel("Share of station-hours (%)")
    axis.set_title("Availability groups by hour of day (test split)")
    axis.legend(loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=3)
    save(figure, out / "group-by-hour", png)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--sortie", type=Path, default=ROOT / "assets" / "clusters")
    parser.add_argument("--png", action="store_true", help="also write PNG copies")
    args = parser.parse_args()
    args.sortie.mkdir(parents=True, exist_ok=True)
    use_poster_style()

    model = joblib.load(MODEL_FILE)
    report = json.loads((OUTPUT_DIR / "verification.json").read_text(encoding="utf-8"))
    hourly, frozen = load_hourly(), load_frozen_model()
    samples, features, results = test_run(hourly, frozen, model)

    plot_architecture(args.sortie, args.png)
    plot_scatter(features, results, model, args.sortie, args.png)
    plot_separation(report, args.sortie, args.png)
    plot_by_hour(samples, results, args.sortie, args.png)


if __name__ == "__main__":
    main()
