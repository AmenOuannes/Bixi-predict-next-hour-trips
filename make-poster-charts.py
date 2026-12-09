#!/usr/bin/env python3
"""Redraw every project chart with poster-size fonts into assets/affiche/.

- lstm/: the LSTM charts of make-figures.py (saved models evaluated on the test split).
- rnn/: the vanilla-RNN charts of the rnn-optimise work. Its runs are not in the repository,
  so the values are read back from the original SVG charts in assets/ (see svg_chart_data.py).
- random-forest/: configuration comparison from results/random_forest/comparaison_hyperparametres.csv;
  daily totals read back from the original SVG charts (the prediction files are not in the repository).
- donnees/: station activity and trips by condition, from the hourly dataset.

Nothing is retrained. Each chart is written as SVG and as a 300 dpi PNG.

Usage:
    python make-poster-charts.py
    python make-poster-charts.py --groupes rnn random-forest   # only some groups
"""

import argparse
import importlib.util
import json
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import pandas as pd

from chart_style import PNG_DPI, use_poster_style
from svg_chart_data import read_chart

ROOT = Path(__file__).parent
ASSETS = ROOT / "assets"
RF_DIR = ROOT / "results" / "random_forest"
GROUPS = ("lstm", "rnn", "random-forest", "donnees")
PERSISTENCE_COLOR = "0.55"
TARGET_COLORS = {"Arrivals": "C0", "Departures": "C1"}


def load_module(name, filename):
    spec = importlib.util.spec_from_file_location(name, ROOT / filename)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def save(figure, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.tight_layout()
    figure.savefig(path.with_suffix(".svg"), format="svg")
    figure.savefig(path.with_suffix(".png"), dpi=PNG_DPI)
    plt.close(figure)
    print("wrote", path.with_suffix(".png").relative_to(ROOT))


def value_labels(axis, bars, fmt, horizontal=False):
    for bar in bars:
        if horizontal:
            axis.annotate(fmt.format(bar.get_width()), (bar.get_width(), bar.get_y() + bar.get_height() / 2),
                          xytext=(5, 0), textcoords="offset points", va="center", fontsize="small")
        else:
            axis.annotate(fmt.format(bar.get_height()), (bar.get_x() + bar.get_width() / 2, bar.get_height()),
                          xytext=(0, 3), textcoords="offset points", ha="center", fontsize="small")


# ---------------------------------------------------------------- LSTM

def lstm_charts(out):
    figures = load_module("make_figures", "make-figures.py")
    import torch
    from rnn_data import load_split

    results = ROOT / "results" / "lstm"
    data = pd.read_csv(results / "experiences.csv").drop_duplicates(["experience", "graine"], keep="last")
    runs = data[data.experience.isin(figures.MODELS)]
    reference = data[data.experience == "persistance"].iloc[-1]
    summary = runs.groupby("experience").mean(numeric_only=True).loc[list(figures.MODELS)]
    summary.loc["persistance"] = reference[summary.columns].astype(float)
    histories = json.loads((results / "historiques.json").read_text(encoding="utf-8"))
    histories = {key: value for key, value in histories.items() if key.split("/")[0] in figures.MODELS}

    out.mkdir(parents=True, exist_ok=True)
    figures.plot_test_mae(summary, out, True)
    figures.plot_accuracy(summary, out, True)
    figures.plot_accuracy(summary, out, True, within_only=True)
    figures.plot_learning_curves(histories, out, True)
    figures.plot_validation_vs_test(runs, out, True)
    figures.plot_conditions(summary, out, True)
    split_dir = figures.experiments.SPLIT_DIR
    if not (split_dir / "X_test.csv").exists():
        print("skipped the LSTM charts that need the test split (not found)")
        return
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    splits = tuple(load_split(split_dir, name) for name in ("train", "val", "test"))
    predicted = figures.predictions(results / "modeles", splits, device)
    figures.plot_by_hour(splits[2], predicted, out, True)
    sequences = ROOT / "datasets" / "bixi-sequences-fenetre-24h.csv"
    if sequences.exists():
        figures.plot_station(splits[2], predicted, split_dir, sequences, out, True)


# ---------------------------------------------------------------- RNN

def rnn_label(tick):
    """'W24-L1-H64-LR0.0003 [learning_rate]' -> '24 h, 1 layer, 64 units, lr 3e-4'."""
    match = re.match(r"W(\d+)-L(\d+)-H(\d+)-LR([\d.e-]+)", tick)
    if not match:
        return tick
    window, layers, hidden, rate = match.groups()
    return (f"{window} h, {layers} layer{'s' if layers != '1' else ''}, "
            f"{hidden} units, lr {float(rate):.0e}".replace("e-0", "e-"))


def rnn_data():
    """Per-configuration test metrics and learning curves read from the rnn-optimise charts.

    The same configuration appears twice when two search stages trained it; the copies are
    identical, so only the first is kept.
    """
    mae = read_chart(ASSETS / "rnn-test-mae.svg")[0]
    accuracy = read_chart(ASSETS / "rnn-test-accuracy.svg")[0]
    ticks = [label for _, label in sorted(mae.xticks)]
    count = len(ticks)
    by_x = sorted(mae.bars, key=lambda bar: bar["x"])
    # Bars come in pairs per tick (arrivals left, departures right).
    arrivals = [by_x[2 * i]["height"] for i in range(count)]
    departures = [by_x[2 * i + 1]["height"] for i in range(count)]
    rates = sorted(accuracy.bars, key=lambda bar: bar["x"])
    rates = [[rates[4 * i + j]["height"] for j in range(4)] for i in range(count)]
    table = pd.DataFrame({
        "tick": ticks, "mae_arrivals": arrivals, "mae_departures": departures,
        "exact_arrivals": [r[0] for r in rates], "within1_arrivals": [r[1] for r in rates],
        "exact_departures": [r[2] for r in rates], "within1_departures": [r[3] for r in rates],
    })

    validation = read_chart(ASSETS / "rnn-validation-mae.svg")[0]
    training = read_chart(ASSETS / "rnn-training-log-mse.svg")[0]
    curves = {}
    for name, line in zip(validation.legend, validation.lines):
        curves.setdefault(name, {})["validation_mae"] = [v for _, v in line["points"]]
    for name, line in zip(training.legend, training.lines):
        config, split = name.rsplit(" ", 1)
        curves.setdefault(config, {}).setdefault(f"{split}_log_mse", [v for _, v in line["points"]])

    table["config"] = table.tick.str.replace(r"\s*\[.*\]$", "", regex=True)
    table["label"] = [rnn_label(t) if t != "Repeat last hour" else t for t in table.tick]
    models = table[table.tick != "Repeat last hour"].drop_duplicates("config").copy()
    models["best_validation_mae"] = [min(curves[c]["validation_mae"]) for c in models.config]
    persistence = table[table.tick == "Repeat last hour"].iloc[0]
    return models.reset_index(drop=True), persistence, curves


def rnn_charts(out):
    models, persistence, curves = rnn_data()
    colors = {config: f"C{i % 10}" for i, config in enumerate(models.config)}
    labels = list(models.label) + ["Repeat last hour"]
    y = np.arange(len(labels))[::-1]

    def grouped_barh(axis, columns, names, fmt, xlabel):
        height = 0.8 / len(columns)
        for index, (column, name) in enumerate(zip(columns, names)):
            values = list(models[column]) + [persistence[column]]
            bars = axis.barh(y + ((len(columns) - 1) / 2 - index) * height, values, height,
                             label=name, color=TARGET_COLORS[name.split()[0]],
                             alpha=1 if "exact" not in name.lower() else 0.55)
            bars[-1].set_hatch("//")
            value_labels(axis, bars, fmt, horizontal=True)
        axis.set_yticks(y, labels)
        axis.set_xlabel(xlabel)
        axis.grid(axis="x", alpha=0.25)

    figure, axis = plt.subplots(figsize=(13, 11))
    grouped_barh(axis, ["mae_arrivals", "mae_departures"], ["Arrivals", "Departures"], "{:.3f}",
                 "Test MAE (trips; lower is better)")
    axis.set_xlim(0, max(persistence.mae_departures, persistence.mae_arrivals) * 1.15)
    axis.set_title("Vanilla RNN: test MAE by configuration\n(ordered by validation MAE, best at the top)")
    axis.legend(loc="center right")
    save(figure, out / "rnn-test-mae")

    figure, axes = plt.subplots(1, 2, figsize=(18, 11), sharey=True)
    for axis, columns, title in ((axes[0], ["exact_arrivals", "exact_departures"], "Exact after rounding"),
                                 (axes[1], ["within1_arrivals", "within1_departures"], "Within ±1 trip")):
        grouped_barh(axis, columns, ["Arrivals", "Departures"], "{:.1f}", "Test samples (%)")
        axis.set_xlim(0, 100)
        axis.set_title(title)
    handles, names = axes[0].get_legend_handles_labels()
    figure.legend(handles, names, loc="lower center", ncol=2, bbox_to_anchor=(0.5, -0.04))
    figure.suptitle("Vanilla RNN: share of exact and near-exact predictions")
    save(figure, out / "rnn-test-accuracy")

    figure, axis = plt.subplots(figsize=(13, 11))
    grouped_barh(axis, ["within1_arrivals", "within1_departures"], ["Arrivals", "Departures"], "{:.1f}",
                 "Test samples within one trip (%)")
    axis.set_xlim(0, 100)
    axis.set_title("Vanilla RNN: predictions within ±1 trip")
    axis.legend(loc="center right")
    save(figure, out / "rnn-test-raw-within-1")

    figure, axes = plt.subplots(1, 2, figsize=(18, 8), sharey=True)
    for axis, key, title in ((axes[0], "train_log_mse", "Training"), (axes[1], "val_log_mse", "Validation")):
        for config, label in zip(models.config, models.label):
            values = curves[config][key]
            axis.plot(range(1, len(values) + 1), values, color=colors[config], label=label)
        axis.set_title(title)
        axis.set_xlabel("Epoch")
        axis.set_xticks(range(1, 11))
        axis.grid(alpha=0.25)
    axes[0].set_ylabel("Log-MSE (lower is better)")
    handles, names = axes[0].get_legend_handles_labels()
    figure.legend(handles, names, loc="center left", bbox_to_anchor=(1.0, 0.5), title="Configuration")
    figure.suptitle("Vanilla RNN: training and validation log-MSE")
    save(figure, out / "rnn-training-log-mse")

    figure, axis = plt.subplots(figsize=(13, 8))
    for config, label in zip(models.config, models.label):
        values = curves[config]["validation_mae"]
        axis.plot(range(1, len(values) + 1), values, color=colors[config], marker="o", label=label)
    axis.set_title("Vanilla RNN: validation MAE by epoch")
    axis.set_xlabel("Epoch")
    axis.set_ylabel("Mean MAE (trips; lower is better)")
    axis.set_xticks(range(1, 11))
    axis.grid(alpha=0.25)
    axis.legend(loc="center left", bbox_to_anchor=(1.0, 0.5), title="Configuration")
    save(figure, out / "rnn-validation-mae")

    figure, axis = plt.subplots(figsize=(13, 8))
    test = (models.mae_arrivals + models.mae_departures) / 2
    for config, label, val, mae in zip(models.config, models.label, models.best_validation_mae, test):
        axis.scatter(val, mae, s=160, color=colors[config], label=label, zorder=3)
    low = min(models.best_validation_mae.min(), test.min())
    high = max(models.best_validation_mae.max(), test.max())
    axis.plot([low, high], [low, high], linestyle="--", color="gray", linewidth=1.5, label="Validation = test")
    axis.set_title("Vanilla RNN: validation vs test MAE")
    axis.set_xlabel("Best validation MAE (trips)")
    axis.set_ylabel("Test MAE, mean of both targets (trips)")
    axis.grid(alpha=0.25)
    axis.legend(loc="center left", bbox_to_anchor=(1.0, 0.5), title="Configuration")
    save(figure, out / "rnn-validation-vs-test")
    return models


# ---------------------------------------------------------------- Random forest

def random_forest_charts(out):
    scores = pd.read_csv(RF_DIR / "comparaison_hyperparametres.csv")
    naive = json.loads((RF_DIR / "metriques.json").read_text(encoding="utf-8"))
    targets = (("arrivees_cette_heure", "Arrivals"), ("departs_cette_heure", "Departures"))
    figure, axes = plt.subplots(1, 2, figsize=(18, 8), sharey=True)
    for axis, (target, title) in zip(axes, targets):
        rows = scores[scores.cible == target]
        positions = np.sort(rows.configuration.unique())
        width = 0.38
        for offset, (variant, label, color) in enumerate((("avec_meteo", "With weather", "#E68613"),
                                                          ("sans_meteo", "Without weather", "#2A9D8F"))):
            values = rows[rows.variante == variant].set_index("configuration").MAE_trajets.reindex(positions)
            bars = axis.bar(positions + (offset - 0.5) * width, values, width, label=label, color=color)
            value_labels(axis, bars, "{:.2f}")
        reference = naive[target]["naif_meme_heure_semaine_precedente"]["MAE_trajets"]
        axis.axhline(reference, color="#555555", linestyle="--",
                     label=f"Same hour last week ({reference:.2f})")
        axis.set_title(title)
        axis.set_xlabel("Hyperparameter configuration")
        axis.set_xticks(positions)
        axis.grid(axis="y", alpha=0.25)
        axis.legend(loc="upper left")
    axes[0].set_ylabel("MAE (trips per station-hour)")
    figure.suptitle("Random forest: five sampled configurations, with and without weather")
    save(figure, out / "random-forest-configurations")

    names = ["Observed", "Best RF with weather", "Best RF without weather", "Same hour last week"]
    styles = [dict(color="#263B5A", linewidth=3.2), dict(color="#E68613"), dict(color="#2A9D8F"),
              dict(color="#888888", linestyle="--")]
    for filename, title in (("graphique_comparatif_arrivees.svg", "Arrivals"),
                            ("graphique_comparatif_departs.svg", "Departures")):
        axes_data = read_chart(RF_DIR / filename)[0]
        days = pd.date_range("2025-08-01", periods=len(axes_data.lines[0]["points"]), freq="D")
        figure, axis = plt.subplots(figsize=(15, 7))
        for line, name, style in zip(axes_data.lines, names, styles):
            axis.plot(days, [round(v) for _, v in line["points"]], marker="o", label=name, **style)
        axis.set_title(f"Random forest: daily {title.lower()}, all stations (test month, August 2025)")
        axis.set_ylabel("Trips per day")
        axis.yaxis.set_major_formatter(mticker.FuncFormatter(lambda v, _: f"{v / 1000:.0f}k"))
        axis.xaxis.set_major_formatter(mdates.DateFormatter("%b %d"))
        axis.grid(alpha=0.25)
        axis.legend(loc="lower left", ncol=2)
        save(figure, out / f"random-forest-daily-{title.lower()}")


# ---------------------------------------------------------------- dataset

def dataset_charts(out):
    visual = load_module("visualize_station_hour_data", "visualize-station-hour-data.py")
    if not visual.DATA_FILE.exists():
        print("skipped the dataset charts (hourly CSV not found)")
        return
    print("reading the hourly dataset (about a minute)")
    zero, consecutive, totals = visual.aggregate_visualization_data(visual.DATA_FILE)
    day = visual.ZERO_ACTIVITY_DATE
    for series, filename, title in (
        (visual.filter_hour(zero, day), "stations-zero-activite-par-heure",
         "Stations with no arrival and no departure in the hour"),
        (visual.filter_hour(consecutive, day), "stations-zero-activite-deux-heures",
         "Stations with no activity for two consecutive hours"),
    ):
        hours = [pd.Timestamp(hour).hour for hour, _ in series]
        figure, axis = plt.subplots(figsize=(13, 7))
        axis.plot(hours, [value for _, value in series], color="#087e8b", marker="o")
        axis.set_title(f"{title}\nAugust 1, 2025")
        axis.set_xlabel("Hour of day (local time)")
        axis.set_ylabel("Stations (%)")
        axis.set_ylim(0, 100)
        axis.set_xticks(range(0, 24, 2))
        axis.grid(alpha=0.25)
        save(figure, out / filename)

    threshold = visual.median_temperature(visual.WEATHER_FILE)
    labels = {
        "pluie": ("No rain", "Rain"),
        "soleil": ("Cloudy", "Low cloud"),
        "chaud": (f"Below\n{threshold:.1f} °C", f"{threshold:.1f} °C\nor more"),
        "travaux": ("No road work\nwithin 2 km", "Road work\nwithin 2 km"),
    }
    groups = [(feature, value) for feature in labels for value in ("0", "1")]
    departures = [totals[f][v][1] / 1e6 for f, v in groups]
    arrivals = [totals[f][v][2] / 1e6 for f, v in groups]
    x = np.arange(len(groups)) + np.repeat(np.arange(len(labels)) * 0.6, 2)
    width = 0.38
    figure, axis = plt.subplots(figsize=(16, 8))
    value_labels(axis, axis.bar(x - width / 2, departures, width, color=TARGET_COLORS["Departures"],
                                label="Departures"), "{:.1f}M")
    value_labels(axis, axis.bar(x + width / 2, arrivals, width, color=TARGET_COLORS["Arrivals"],
                                label="Arrivals"), "{:.1f}M")
    axis.set_xticks(x, [labels[f][int(v)] for f, v in groups], fontsize="small")
    axis.set_ylabel("Trips (millions)")
    axis.set_title("BIXI trips by weather and nearby road work (May to August 2025)")
    axis.grid(axis="y", alpha=0.25)
    axis.legend()
    save(figure, out / "deplacements-par-conditions")


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--sortie", type=Path, default=ASSETS / "affiche")
    parser.add_argument("--groupes", nargs="+", choices=GROUPS, default=list(GROUPS))
    args = parser.parse_args()
    use_poster_style()
    for group in args.groupes:
        {"lstm": lstm_charts, "rnn": rnn_charts, "random-forest": random_forest_charts,
         "donnees": dataset_charts}[group](args.sortie / group)


if __name__ == "__main__":
    main()
