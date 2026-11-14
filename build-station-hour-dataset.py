#!/usr/bin/env python3
"""Compte les départs et arrivées BIXI par station et heure locale."""

import csv
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from zoneinfo import ZoneInfo


TRIPS_FILE = (
    Path(__file__).parent
    / "datasets/DonneesOuvertes2025_010203040506070809101112_filtered_2025-05-01_2025-08-31.csv"
)
MONTREAL = ZoneInfo("America/Montreal")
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


if __name__ == "__main__":
    counts = count_trips_by_hour(TRIPS_FILE)
    print(f"{len(counts):,} couples station–heure avec trajets")
    print(f"Départs : {sum(pair[0] for pair in counts.values()):,}")
    print(f"Arrivées : {sum(pair[1] for pair in counts.values()):,}")
