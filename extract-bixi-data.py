#!/usr/bin/env python3
"""Create a bar chart of unique BIXI stations by arrondissement."""

import argparse
import csv
import html
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path


DATA_FILE = Path(__file__).parent / "datasets" / "DonneesOuvertes2025_010203040506070809101112_filtered_2025.csv"
PERIOD_DATA_FILE = Path(__file__).parent / "datasets" / "DonneesOuvertes2025_010203040506070809101112_filtered_2025-05-01_2025-08-31.csv"
OUTPUT_FILE = Path(__file__).parent / "bixi-stations-par-arrondissement.svg"
TOP_STATIONS_FILE = Path(__file__).parent / "bixi-top-100-stations-mai-aout-2025.csv"
PERIOD_START = datetime(2025, 5, 1, tzinfo=timezone.utc)
PERIOD_END = datetime(2025, 9, 1, tzinfo=timezone.utc)
TIME_COLUMN = "STARTTIMEMS"


def extract_period(source: Path, output: Path) -> int:
    """Écrit dans un nouveau CSV les trajets commencés entre mai et août 2025."""
    if source.resolve() == output.resolve():
        raise ValueError("Le CSV source et le CSV de sortie doivent être différents.")

    period_start_ms = int(PERIOD_START.timestamp() * 1000)
    period_end_ms = int(PERIOD_END.timestamp() * 1000)
    count = 0
    with source.open("r", encoding="utf-8-sig", newline="") as input_file:
        reader = csv.DictReader(input_file)
        if TIME_COLUMN not in (reader.fieldnames or []):
            raise ValueError(f"Colonne CSV manquante : {TIME_COLUMN}")
        with output.open("w", encoding="utf-8", newline="") as output_file:
            writer = csv.DictWriter(output_file, fieldnames=reader.fieldnames)
            writer.writeheader()
            for row in reader:
                try:
                    start_ms = int(row.get(TIME_COLUMN, ""))
                except (TypeError, ValueError):
                    continue
                if period_start_ms <= start_ms < period_end_ms:
                    writer.writerow(row)
                    count += 1
    return count


def analyze_stations(csv_path: Path) -> tuple[dict[str, int], dict[tuple[str, str], list[int]]]:
    stations: dict[str, set[str]] = defaultdict(set)
    usage: dict[tuple[str, str], list[int]] = defaultdict(lambda: [0, 0])
    station_columns = (
        ("STARTSTATIONNAME", "STARTSTATIONARRONDISSEMENT"),
        ("ENDSTATIONNAME", "ENDSTATIONARRONDISSEMENT"),
    )

    with csv_path.open("r", encoding="utf-8-sig", newline="") as csv_file:
        reader = csv.DictReader(csv_file)
        required = {column for pair in station_columns for column in pair}
        required.add(TIME_COLUMN)
        missing = required - set(reader.fieldnames or [])
        if missing:
            raise ValueError(f"Colonnes CSV manquantes : {', '.join(sorted(missing))}")

        period_start_ms = int(PERIOD_START.timestamp() * 1000)
        period_end_ms = int(PERIOD_END.timestamp() * 1000)
        for row in reader:
            try:
                start_ms = int(row.get(TIME_COLUMN, ""))
            except (TypeError, ValueError):
                continue
            if not period_start_ms <= start_ms < period_end_ms:
                continue
            for index, (name_column, borough_column) in enumerate(station_columns):
                name = (row.get(name_column) or "").strip()
                borough = (row.get(borough_column) or "").strip()
                if name and borough:
                    stations[borough].add(name)
                    usage[(name, borough)][index] += 1

    if not stations:
        raise ValueError("Aucune station avec un arrondissement valide dans le CSV.")
    borough_counts = {borough: len(names) for borough, names in stations.items()}
    return borough_counts, usage


def write_top_stations(usage: dict[tuple[str, str], list[int]], output_path: Path) -> list[tuple[str, str, int, int, int]]:
    """Écrit le classement des 100 stations les plus utilisées dans un CSV."""
    rows = sorted(
        (
            (name, borough, counts[0], counts[1], sum(counts))
            for (name, borough), counts in usage.items()
        ),
        key=lambda row: (-row[4], row[0].casefold(), row[1].casefold()),
    )[:100]

    with output_path.open("w", encoding="utf-8", newline="") as output_file:
        writer = csv.writer(output_file)
        writer.writerow(("rang", "station", "arrondissement", "departs", "arrivees", "usages_total"))
        for rank, (name, borough, departures, arrivals, total) in enumerate(rows, start=1):
            writer.writerow((rank, name, borough, departures, arrivals, total))
    return rows


def write_chart(counts: dict[str, int], output_path: Path) -> None:
    rows = sorted(counts.items(), key=lambda item: (-item[1], item[0].casefold()))
    label_width = 340
    chart_width = 700
    row_height = 34
    top = 80
    height = top + len(rows) * row_height + 30
    max_count = max(count for _, count in rows)

    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{label_width + chart_width + 90}" height="{height}" viewBox="0 0 {label_width + chart_width + 90} {height}">',
        '<rect width="100%" height="100%" fill="white"/>',
        '<text x="24" y="38" font-family="Arial, sans-serif" font-size="22" font-weight="bold">Stations BIXI uniques par arrondissement — mai à août 2025</text>',
    ]

    for index, (borough, count) in enumerate(rows):
        y = top + index * row_height
        bar_width = max(2, count / max_count * chart_width)
        parts.extend(
            (
                f'<text x="{label_width - 12}" y="{y + 17}" text-anchor="end" font-family="Arial, sans-serif" font-size="13">{html.escape(borough)}</text>',
                f'<rect x="{label_width}" y="{y}" width="{bar_width:.1f}" height="22" rx="3" fill="#087e8b"/>',
                f'<text x="{label_width + bar_width + 8:.1f}" y="{y + 17}" font-family="Arial, sans-serif" font-size="13">{count}</text>',
            )
        )

    parts.append("</svg>")
    output_path.write_text("\n".join(parts), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Crée un graphique des stations BIXI uniques observées entre mai et août 2025."
    )
    parser.add_argument("csv", nargs="?", type=Path, help="CSV source de données BIXI")
    parser.add_argument("--period-csv", type=Path, default=PERIOD_DATA_FILE, help="CSV extrait de mai à août 2025")
    parser.add_argument("-o", "--output", type=Path, default=OUTPUT_FILE, help="Fichier SVG de sortie")
    args = parser.parse_args()

    source = args.csv or (DATA_FILE if DATA_FILE.exists() else PERIOD_DATA_FILE)
    if source.resolve() != args.period_csv.resolve():
        trips = extract_period(source, args.period_csv)
        print(f"CSV période créé : {args.period_csv} ({trips:,} trajets)")
    counts, usage = analyze_stations(args.period_csv)
    top_stations = write_top_stations(usage, TOP_STATIONS_FILE)
    write_chart(counts, args.output)
    print(f"Graphique créé : {args.output} ({len(counts)} arrondissements)")
    print(f"Top 100 créé : {TOP_STATIONS_FILE}")
    print("# | Station | Arrondissement | Départs | Arrivées | Usages")
    for rank, (name, borough, departures, arrivals, total) in enumerate(top_stations, start=1):
        print(f"{rank} | {name} | {borough} | {departures:,} | {arrivals:,} | {total:,}")
    print("Période : 1 mai au 31 août 2025; un usage compte chaque départ ou arrivée à une station.")


if __name__ == "__main__":
    main()
