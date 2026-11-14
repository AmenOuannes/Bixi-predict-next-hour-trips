#!/usr/bin/env python3
"""Prépare les comptes de trajets BIXI par station et heure locale."""

import csv
import os
import tempfile
from collections import defaultdict
from datetime import datetime, timedelta, timezone
from pathlib import Path
from zoneinfo import ZoneInfo


TRIPS_FILE = (
    Path(__file__).parent
    / "datasets/DonneesOuvertes2025_010203040506070809101112_filtered_2025-05-01_2025-08-31.csv"
)
OUTPUT_FILE = Path(__file__).parent / "datasets/bixi-stations-heures-mai-aout-2025.csv"
MONTREAL = ZoneInfo("America/Montreal")
PERIOD_START = datetime(2025, 5, 1, tzinfo=MONTREAL)
PERIOD_END = datetime(2025, 9, 1, tzinfo=MONTREAL)
EVENTS = (
    ("STARTSTATIONNAME", "STARTSTATIONARRONDISSEMENT", "STARTTIMEMS"),
    ("ENDSTATIONNAME", "ENDSTATIONARRONDISSEMENT", "ENDTIMEMS"),
)


def count_trips_by_hour(
    csv_path: Path,
) -> dict[tuple[str, str, datetime], list[int]]:
    """Retourne (station, arrondissement, heure locale) -> [départs, arrivées]."""
    counts: dict[tuple[str, str, datetime], list[int]] = defaultdict(lambda: [0, 0])
    with csv_path.open("r", encoding="utf-8-sig", newline="") as source:
        reader = csv.DictReader(source)
        required = {column for event in EVENTS for column in event}
        missing = required - set(reader.fieldnames or [])
        if missing:
            raise ValueError(f"Colonnes BIXI manquantes : {', '.join(sorted(missing))}")

        for row in reader:
            for index, (name_column, borough_column, time_column) in enumerate(EVENTS):
                name = (row[name_column] or "").strip()
                borough = (row[borough_column] or "").strip()
                if not name or not borough:
                    continue
                try:
                    timestamp = int(row[time_column])
                    local_hour = datetime.fromtimestamp(
                        timestamp / 1000, tz=timezone.utc
                    ).astimezone(MONTREAL).replace(minute=0, second=0, microsecond=0)
                except (TypeError, ValueError, OverflowError, OSError):
                    continue
                if local_hour.year != 2025 or not 5 <= local_hour.month <= 8:
                    continue
                counts[(name, borough, local_hour)][index] += 1

    return dict(counts)


def write_hourly_csv(
    counts: dict[tuple[str, str, datetime], list[int]],
    output: Path,
    start: datetime = PERIOD_START,
    end: datetime = PERIOD_END,
) -> int:
    """Écrit les heures, y compris celles sans trajet, pour chaque station observée."""
    if not counts:
        raise ValueError("Aucune station avec des trajets dans la période.")
    stations = sorted(
        {(name, borough) for name, borough, _ in counts},
        key=lambda station: (station[1].casefold(), station[0].casefold()),
    )
    start_utc = start.astimezone(timezone.utc)
    current_utc = start_utc
    end_utc = end.astimezone(timezone.utc)
    temporary_path = None
    written = 0
    try:
        with tempfile.NamedTemporaryFile(
            mode="w", encoding="utf-8", newline="", dir=output.parent,
            prefix=f".{output.name}.", suffix=".tmp", delete=False,
        ) as temporary_file:
            temporary_path = Path(temporary_file.name)
            writer = csv.writer(temporary_file)
            writer.writerow((
                "station", "arrondissement", "heure",
                "arrivees_heure_precedente", "departs_heure_precedente",
                "arrivees_cette_heure", "departs_cette_heure",
            ))
            while current_utc < end_utc:
                hour = current_utc.astimezone(MONTREAL)
                previous_hour = (current_utc - timedelta(hours=1)).astimezone(MONTREAL)
                for name, borough in stations:
                    departures, arrivals = counts.get((name, borough, hour), (0, 0))
                    if current_utc == start_utc:
                        previous_arrivals = previous_departures = ""
                    else:
                        previous_departures, previous_arrivals = counts.get(
                            (name, borough, previous_hour), (0, 0)
                        )
                    writer.writerow((
                        name, borough, hour.isoformat(), previous_arrivals,
                        previous_departures, arrivals, departures,
                    ))
                    written += 1
                current_utc += timedelta(hours=1)
        os.replace(temporary_path, output)
    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)
    return written


if __name__ == "__main__":
    counts = count_trips_by_hour(TRIPS_FILE)
    rows = write_hourly_csv(counts, OUTPUT_FILE)
    print(f"{rows:,} lignes station–heure écrites dans {OUTPUT_FILE}")
    print("Première heure : comptes précédents inconnus (cellules vides).")
