#!/usr/bin/env python3
"""Prépare les comptes de trajets BIXI par station et heure locale."""

import argparse
import csv
import os
import tempfile
from collections import defaultdict
from datetime import datetime, timedelta, timezone
from math import asin, cos, radians, sin, sqrt
from pathlib import Path
from zoneinfo import ZoneInfo


TRIPS_FILE = (
    Path(__file__).parent
    / "datasets/DonneesOuvertes2025_010203040506070809101112_filtered_2025-05-01_2025-08-31.csv"
)
OUTPUT_FILE = Path(__file__).parent / "datasets/bixi-stations-heures-mai-aout-2025.csv"
WEATHER_FILE = Path(__file__).parent / "datasets/meteo-montreal-2025-05-01_2025-08-31.csv"
WORKS_FILE = Path(__file__).parent / "datasets/entraves-travaux-en-cours_filtered_2025-05-01_2025-08-31.csv"
MONTREAL = ZoneInfo("America/Montreal")
PERIOD_START = datetime(2025, 5, 1, tzinfo=MONTREAL)
PERIOD_END = datetime(2025, 9, 1, tzinfo=MONTREAL)
EVENTS = (
    ("STARTSTATIONNAME", "STARTSTATIONARRONDISSEMENT", "STARTTIMEMS", "STARTSTATIONLATITUDE", "STARTSTATIONLONGITUDE"),
    ("ENDSTATIONNAME", "ENDSTATIONARRONDISSEMENT", "ENDTIMEMS", "ENDSTATIONLATITUDE", "ENDSTATIONLONGITUDE"),
)


def count_trips_by_hour(
    csv_path: Path,
    station_positions: dict[tuple[str, str], tuple[float, float]] | None = None,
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
            for index, (name_column, borough_column, time_column, lat_column, lon_column) in enumerate(EVENTS):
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
                if station_positions is not None and (name, borough) not in station_positions:
                    try:
                        lat = float(row[lat_column])
                        lon = float(row[lon_column])
                        if -90 <= lat <= 90 and -180 <= lon <= 180:
                            station_positions[(name, borough)] = (lat, lon)
                    except (TypeError, ValueError):
                        pass

    return dict(counts)


def load_weather(path: Path) -> dict[datetime, tuple[str, str, str]]:
    """Indexe les indicateurs météo de Meteostat par heure UTC."""
    weather = {}
    with path.open("r", encoding="utf-8-sig", newline="") as source:
        reader = csv.DictReader(source)
        required = {"year", "month", "day", "hour", "pluie", "soleil", "chaud"}
        missing = required - set(reader.fieldnames or [])
        if missing:
            raise ValueError(f"Colonnes météo manquantes : {', '.join(sorted(missing))}")
        for row in reader:
            hour = datetime(
                int(row["year"]), int(row["month"]), int(row["day"]),
                int(row["hour"]), tzinfo=timezone.utc,
            )
            weather[hour] = (row["pluie"], row["soleil"], row["chaud"])
    return weather


def load_works(path: Path) -> list[tuple[float, float, datetime, datetime, datetime]]:
    """Charge les travaux, leurs périodes et leur date de disponibilité."""
    works = []
    with path.open("r", encoding="utf-8-sig", newline="") as source:
        reader = csv.DictReader(source)
        required = {"latitude", "longitude", "duration_start_date", "duration_end_date", "load_date"}
        missing = required - set(reader.fieldnames or [])
        if missing:
            raise ValueError(f"Colonnes travaux manquantes : {', '.join(sorted(missing))}")
        for row in reader:
            if not all(row[column] for column in required):
                continue
            lat, lon = float(row["latitude"]), float(row["longitude"])
            if not (-90 <= lat <= 90 and -180 <= lon <= 180):
                continue
            start = datetime.fromisoformat(row["duration_start_date"].replace("Z", "+00:00"))
            end = datetime.fromisoformat(row["duration_end_date"].replace("Z", "+00:00"))
            loaded = datetime.fromisoformat(row["load_date"].replace("Z", "+00:00"))
            if any(value.tzinfo is None for value in (start, end, loaded)):
                raise ValueError("Dates des travaux sans fuseau horaire.")
            works.append((lat, lon, start.astimezone(timezone.utc), end.astimezone(timezone.utc), loaded.astimezone(timezone.utc)))
    return works


def within_two_km(lat1: float, lon1: float, lat2: float, lon2: float) -> bool:
    """Mesure la distance à vol d'oiseau entre la station et un chantier."""
    lat_diff = radians(lat2 - lat1)
    lon_diff = radians(lon2 - lon1)
    a = sin(lat_diff / 2) ** 2 + cos(radians(lat1)) * cos(radians(lat2)) * sin(lon_diff / 2) ** 2
    return 2 * 6371 * asin(min(1, sqrt(a))) <= 2


def write_hourly_csv(
    counts: dict[tuple[str, str, datetime], list[int]],
    output: Path,
    start: datetime = PERIOD_START,
    end: datetime = PERIOD_END,
    *,
    station_positions: dict[tuple[str, str], tuple[float, float]],
    weather: dict[datetime, tuple[str, str, str]],
    works: list[tuple[float, float, datetime, datetime, datetime]],
) -> int:
    """Écrit les heures, y compris celles sans trajet, pour chaque station observée."""
    if not counts:
        raise ValueError("Aucune station avec des trajets dans la période.")
    stations = sorted(
        {(name, borough) for name, borough, _ in counts},
        key=lambda station: (station[1].casefold(), station[0].casefold()),
    )
    missing_positions = set(stations) - set(station_positions)
    if missing_positions:
        raise ValueError(f"Coordonnées absentes pour {len(missing_positions)} station(s).")
    nearby_works = {
        station: [work for work in works if within_two_km(*station_positions[station], work[0], work[1])]
        for station in stations
    }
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
            writer = csv.writer(temporary_file, lineterminator="\n")
            writer.writerow((
                "station", "arrondissement", "heure",
                "arrivees_heure_precedente", "departs_heure_precedente",
                "pluie", "soleil", "chaud", "travaux",
                "arrivees_cette_heure", "departs_cette_heure",
            ))
            while current_utc < end_utc:
                hour = current_utc.astimezone(MONTREAL)
                previous_utc = current_utc - timedelta(hours=1)
                previous_hour = previous_utc.astimezone(MONTREAL)
                rain, sun, hot = weather.get(previous_utc, ("", "", ""))
                for name, borough in stations:
                    station = (name, borough)
                    departures, arrivals = counts.get((name, borough, hour), (0, 0))
                    if current_utc == start_utc:
                        previous_arrivals = previous_departures = ""
                    else:
                        previous_departures, previous_arrivals = counts.get(
                            (name, borough, previous_hour), (0, 0)
                        )
                    work_nearby = any(
                        work_start < current_utc + timedelta(hours=1)
                        and work_end >= current_utc
                        and loaded <= current_utc
                        for _, _, work_start, work_end, loaded in nearby_works[station]
                    )
                    writer.writerow((
                        name, borough, hour.isoformat(), previous_arrivals,
                        previous_departures, rain, sun, hot, str(work_nearby).lower(),
                        arrivals, departures,
                    ))
                    written += 1
                current_utc += timedelta(hours=1)
        os.replace(temporary_path, output)
    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)
    return written


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Crée le CSV BIXI horaire de mai à août 2025."
    )
    parser.parse_args()
    positions = {}
    counts = count_trips_by_hour(TRIPS_FILE, positions)
    rows = write_hourly_csv(
        counts, OUTPUT_FILE, station_positions=positions,
        weather=load_weather(WEATHER_FILE), works=load_works(WORKS_FILE),
    )
    print(f"{rows:,} lignes station–heure écrites dans {OUTPUT_FILE}")
    print("Première heure : comptes précédents inconnus (cellules vides).")


if __name__ == "__main__":
    main()
