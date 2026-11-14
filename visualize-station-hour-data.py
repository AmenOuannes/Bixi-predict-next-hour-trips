#!/usr/bin/env python3
"""Create SVG charts from the BIXI station-hour dataset."""

import argparse
import csv
import html
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from typing import Iterator


DATA_FILE = Path(__file__).parent / "datasets/bixi-stations-heures-mai-aout-2025.csv"
WEATHER_FILE = Path(__file__).parent / "datasets/meteo-montreal-2025-05-01_2025-08-31.csv"
ASSETS_DIR = Path(__file__).parent / "assets"
REQUIRED_COLUMNS = {
    "station", "arrondissement", "heure",
    "arrivees_heure_precedente", "departs_heure_precedente",
    "pluie", "soleil", "chaud", "travaux",
    "arrivees_cette_heure", "departs_cette_heure",
}
WEATHER_FEATURES = ("soleil", "chaud", "pluie")
CONDITION_LABELS = {
    "soleil": {"0": "More clouds", "1": "Low cloud (cldc <= 2)"},
    "chaud": {"0": "Below median temp", "1": "At or above median temp"},
    "pluie": {"0": "No precipitation", "1": "Precipitation > 0 mm"},
    "travaux": {"0": "No active works within 2 km", "1": "Active works within 2 km"},
}
ZERO_ACTIVITY_DATE = "2025-08-01"


def read_rows(csv_path: Path) -> Iterator[dict[str, str]]:
    """Yield rows in a streaming manner and validate the input header."""
    with csv_path.open("r", encoding="utf-8-sig", newline="") as source:
        reader = csv.DictReader(source)
        missing = REQUIRED_COLUMNS - set(reader.fieldnames or [])
        if missing:
            raise ValueError(f"Colonnes requises manquantes : {', '.join(sorted(missing))}")
        yield from reader


def aggregate_visualization_data(
    csv_path: Path,
) -> tuple[list[tuple[str, float]], list[tuple[str, float]], dict[str, dict[str, list[int]]]]:
    """Aggregate the requested percentages and trip totals in one CSV pass."""
    hourly: dict[str, dict[str, int]] = defaultdict(lambda: {
        "stations": 0,
        "zero_activity": 0,
        "consecutive_stations": 0,
        "consecutive_zero": 0,
    })
    weather_totals = {
        feature: {"0": [0, 0, 0], "1": [0, 0, 0]}
        for feature in (*WEATHER_FEATURES, "travaux")
    }

    for row in read_rows(csv_path):
        hour = row["heure"]
        try:
            arrivals = int(row["arrivees_cette_heure"])
            departures = int(row["departs_cette_heure"])
        except (TypeError, ValueError) as error:
            raise ValueError(f"Comptes de trajets invalides pour {hour}.") from error

        stats = hourly[hour]
        stats["stations"] += 1
        if arrivals == 0 and departures == 0:
            stats["zero_activity"] += 1

        previous = (row["arrivees_heure_precedente"], row["departs_heure_precedente"])
        if previous != ("", ""):
            if "" in previous:
                raise ValueError(f"Comptes précédents incomplets pour {hour}.")
            try:
                previous_arrivals, previous_departures = map(int, previous)
            except ValueError as error:
                raise ValueError(f"Comptes précédents invalides pour {hour}.") from error
            stats["consecutive_stations"] += 1
            if (
                arrivals == 0 and departures == 0
                and previous_arrivals == 0 and previous_departures == 0
            ):
                stats["consecutive_zero"] += 1

        work_value = row["travaux"]
        if work_value not in ("true", "false"):
            raise ValueError(f"Valeur travaux invalide pour {hour}: {work_value!r}.")
        condition_values = {**{feature: row[feature] for feature in WEATHER_FEATURES},
                            "travaux": "1" if work_value == "true" else "0"}

        for feature, value in condition_values.items():
            if value == "":
                continue
            if value not in ("0", "1"):
                raise ValueError(f"Valeur {feature} invalide pour {hour}: {value!r}.")
            summary = weather_totals[feature][value]
            summary[0] += 1
            summary[1] += departures
            summary[2] += arrivals

    zero_activity = []
    consecutive_zero = []
    for hour, stats in sorted(hourly.items(), key=lambda item: datetime.fromisoformat(item[0])):
        if stats["stations"]:
            zero_activity.append((hour, stats["zero_activity"] * 100 / stats["stations"]))
        if stats["consecutive_stations"]:
            consecutive_zero.append((
                hour,
                stats["consecutive_zero"] * 100 / stats["consecutive_stations"],
            ))
    return zero_activity, consecutive_zero, weather_totals


def write_line_chart(
    series: list[tuple[str, float]], output: Path, title: str, y_label: str,
) -> None:
    """Write one hourly percentage time series as an SVG line chart."""
    if not series:
        raise ValueError(f"Aucune donnée à tracer pour {title}.")
    width, height = 1400, 520
    left, right, top, bottom = 82, 28, 72, 76
    plot_width, plot_height = width - left - right, height - top - bottom
    points = []
    for index, (_, value) in enumerate(series):
        x = left + index * plot_width / max(1, len(series) - 1)
        y = top + (100 - value) * plot_height / 100
        points.append(f"{x:.2f},{y:.2f}")

    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" role="img" aria-label="{html.escape(title)}" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="#ffffff"/>',
        f'<text x="{left}" y="38" font-family="Arial,sans-serif" font-size="23" font-weight="bold">{html.escape(title)}</text>',
    ]
    for value in range(0, 101, 20):
        y = top + (100 - value) * plot_height / 100
        parts.append(f'<line x1="{left}" y1="{y:.2f}" x2="{width-right}" y2="{y:.2f}" stroke="#d9e1e8"/>')
        parts.append(f'<text x="{left-12}" y="{y+5:.2f}" text-anchor="end" font-family="Arial,sans-serif" font-size="12">{value}%</text>')

    one_day = series[0][0][:10] == series[-1][0][:10]
    tick_indices = sorted({round(index * (len(series) - 1) / 4) for index in range(5)})
    month_names = ("Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec")
    for index in tick_indices:
        timestamp = datetime.fromisoformat(series[index][0])
        x = left + index * plot_width / max(1, len(series) - 1)
        label = timestamp.strftime("%H:%M") if one_day else f"{month_names[timestamp.month - 1]} {timestamp.day:02d}"
        parts.append(f'<line x1="{x:.2f}" y1="{top}" x2="{x:.2f}" y2="{height-bottom}" stroke="#eef1f4"/>')
        parts.append(f'<text x="{x:.2f}" y="{height-bottom+24}" text-anchor="middle" font-family="Arial,sans-serif" font-size="12">{label}</text>')

    parts.extend((
        f'<polyline points="{" ".join(points)}" fill="none" stroke="#087e8b" stroke-width="1.7" stroke-linejoin="round" stroke-linecap="round"/>',
        f'<text x="{left + plot_width/2:.1f}" y="{height-12}" text-anchor="middle" font-family="Arial,sans-serif" font-size="13">{"Hour of day (America/Montreal)" if one_day else "Local date and hour (America/Montreal)"}</text>',
        f'<text transform="translate(20 {top+plot_height/2:.1f}) rotate(-90)" text-anchor="middle" font-family="Arial,sans-serif" font-size="13">{html.escape(y_label)}</text>',
        "</svg>",
    ))
    output.write_text("\n".join(parts) + "\n", encoding="utf-8")


def filter_hour(series: list[tuple[str, float]], day: str) -> list[tuple[str, float]]:
    """Keep points from one local calendar day."""
    return [(hour, value) for hour, value in series if hour.startswith(day + "T")]


def median_temperature(csv_path: Path) -> float:
    """Return the median available temperature for the analysis period."""
    temperatures = []
    with csv_path.open("r", encoding="utf-8-sig", newline="") as source:
        reader = csv.DictReader(source)
        if "temp" not in (reader.fieldnames or []):
            raise ValueError(f"Colonne météo manquante : temp dans {csv_path}")
        for row in reader:
            if row["temp"]:
                temperatures.append(float(row["temp"]))
    if not temperatures:
        raise ValueError(f"Aucune température disponible dans {csv_path}")
    temperatures.sort()
    middle = len(temperatures) // 2
    if len(temperatures) % 2:
        return temperatures[middle]
    return (temperatures[middle - 1] + temperatures[middle]) / 2


def write_condition_bar_chart(
    condition_totals: dict[str, dict[str, list[int]]], output: Path,
    hot_threshold: float,
) -> None:
    """Write departure and arrival totals by weather and nearby-work flags."""
    width, height = 1400, 660
    left, right, top, bottom = 100, 35, 95, 155
    plot_width, plot_height = width - left - right, height - top - bottom
    values = [count for feature in condition_totals.values() for category in feature.values() for count in category[1:3]]
    maximum = max(values, default=0) or 1
    categories = tuple(condition_totals)
    hot_labels = {
        "0": f"Below median ({hot_threshold:.1f}°C)",
        "1": f"At/above median ({hot_threshold:.1f}°C)",
    }
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" role="img" aria-label="BIXI trips by weather and nearby road works" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="#ffffff"/>',
        f'<text x="{left}" y="38" font-family="Arial,sans-serif" font-size="23" font-weight="bold">BIXI trips by weather and nearby road works — May to August 2025</text>',
    ]
    for tick in range(6):
        value = maximum * tick / 5
        y = top + plot_height - tick * plot_height / 5
        parts.append(f'<line x1="{left}" y1="{y:.2f}" x2="{width-right}" y2="{y:.2f}" stroke="#d9e1e8"/>')
        parts.append(f'<text x="{left-12}" y="{y+5:.2f}" text-anchor="end" font-family="Arial,sans-serif" font-size="12">{value/1_000_000:.1f}M</text>')

    group_width = plot_width / (len(categories) * 2)
    bar_width = min(45, group_width * 0.28)
    for feature_index, feature in enumerate(categories):
        for value_index, value in enumerate(("0", "1")):
            group_index = feature_index * 2 + value_index
            center = left + group_width * (group_index + 0.5)
            records, departures, arrivals = condition_totals[feature][value]
            for bar_index, (count, color) in enumerate((
                (departures, "#087e8b"), (arrivals, "#f28e2b"),
            )):
                x = center + (bar_index - 0.5) * (bar_width + 3)
                bar_height = count / maximum * plot_height
                y = top + plot_height - bar_height
                parts.append(f'<rect x="{x:.2f}" y="{y:.2f}" width="{bar_width:.2f}" height="{bar_height:.2f}" fill="{color}"/>')
                parts.append(f'<text x="{x+bar_width/2:.2f}" y="{max(top-6,y-5):.2f}" text-anchor="middle" font-family="Arial,sans-serif" font-size="9">{count/1_000_000:.1f}M</text>')
            parts.append(f'<text x="{center:.2f}" y="{height-bottom+23}" text-anchor="middle" font-family="Arial,sans-serif" font-size="13">{feature}={value}</text>')
            label = hot_labels[value] if feature == "chaud" else CONDITION_LABELS[feature][value]
            parts.append(f'<text x="{center:.2f}" y="{height-bottom+43}" text-anchor="middle" font-family="Arial,sans-serif" font-size="10">{html.escape(label)}</text>')
            parts.append(f'<text x="{center:.2f}" y="{height-bottom+60}" text-anchor="middle" font-family="Arial,sans-serif" font-size="9">{records:,} station-hours</text>')

    legend_y = height - 28
    for index, (label, color) in enumerate((("Departures", "#087e8b"), ("Arrivals", "#f28e2b"))):
        x = width / 2 - 85 + index * 150
        parts.append(f'<rect x="{x}" y="{legend_y-13}" width="14" height="14" fill="{color}"/>')
        parts.append(f'<text x="{x+21}" y="{legend_y}" font-family="Arial,sans-serif" font-size="12">{label}</text>')
    parts.append("</svg>")
    output.write_text("\n".join(parts) + "\n", encoding="utf-8")


def create_charts(csv_path: Path, assets_dir: Path = ASSETS_DIR) -> list[Path]:
    """Aggregate the dataset once and write the four requested SVG charts."""
    zero_activity, consecutive_zero, condition_totals = aggregate_visualization_data(csv_path)
    if not zero_activity:
        raise ValueError(f"Aucune ligne de données dans {csv_path}")
    zero_activity = filter_hour(zero_activity, ZERO_ACTIVITY_DATE)
    consecutive_zero = filter_hour(consecutive_zero, ZERO_ACTIVITY_DATE)
    if not zero_activity or not consecutive_zero:
        raise ValueError(f"Aucune donnée zéro-activité pour le {ZERO_ACTIVITY_DATE}.")
    assets_dir.mkdir(parents=True, exist_ok=True)
    line_charts = (
        ("stations-zero-activite-par-heure.svg", zero_activity,
         "Stations with zero arrivals and departures — August 1, 2025", "Stations with zero activity (%)"),
        ("stations-zero-activite-deux-heures.svg", consecutive_zero,
         "Stations with zero activity for two consecutive hours — August 1, 2025", "Stations with zero activity (%)"),
    )
    paths = []
    for filename, series, title, axis_label in line_charts:
        path = assets_dir / filename
        write_line_chart(series, path, title, axis_label)
        paths.append(path)
    conditions_path = assets_dir / "deplacements-par-conditions.svg"
    write_condition_bar_chart(condition_totals, conditions_path, median_temperature(WEATHER_FILE))
    paths.append(conditions_path)
    return paths


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Create SVG charts from the hourly BIXI dataset."
    )
    parser.add_argument("csv", nargs="?", type=Path, default=DATA_FILE, help="Hourly BIXI CSV")
    args = parser.parse_args()
    try:
        charts = create_charts(args.csv)
    except (OSError, ValueError) as error:
        parser.error(str(error))
    for chart in charts:
        print(chart)


if __name__ == "__main__":
    main()
