#!/usr/bin/env python3
"""Extrait la météo horaire de Montréal de mai à août 2025."""

import csv
import gzip
import io
import os
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from urllib.request import urlopen


URL = "https://data.meteostat.net/hourly/2025/71627.csv.gz"
OUTPUT_FILE = Path(__file__).parent / "datasets" / "meteo-montreal-2025-05-01_2025-08-31.csv"
REQUIRED_COLUMNS = {"year", "month", "day", "hour", "prcp", "cldc", "temp"}
FLAG_COLUMNS = ("pluie", "soleil", "chaud")


def fetch_headers() -> list[str]:
    """Lit uniquement la première ligne du CSV compressé."""
    with urlopen(URL, timeout=30) as response:
        with gzip.GzipFile(fileobj=response) as compressed:
            with io.TextIOWrapper(compressed, encoding="utf-8-sig", newline="") as text:
                headers = next(csv.reader(text), None)
    if not headers:
        raise ValueError("Le fichier Meteostat ne contient pas d'en-têtes.")
    return headers


def weather_flags(row: dict[str, str]) -> tuple[str, str, str]:
    """Retourne pluie, ciel peu nuageux et chaleur; vide si la mesure manque."""
    precipitation = row["prcp"]
    clouds = row["cldc"]
    temperature = row["temp"]
    return (
        str(int(float(precipitation) > 0)) if precipitation else "",
        str(int(float(clouds) <= 2)) if clouds else "",
        str(int(float(temperature) >= 24)) if temperature else "",
    )


def write_weather_csv(output: Path = OUTPUT_FILE) -> tuple[list[str], int]:
    """Télécharge le CSV Meteostat et écrit les mesures de mai à août 2025."""
    temporary_path = None
    try:
        with urlopen(URL, timeout=30) as response:
            with gzip.GzipFile(fileobj=response) as compressed:
                with io.TextIOWrapper(compressed, encoding="utf-8-sig", newline="") as text:
                    reader = csv.DictReader(text)
                    headers = reader.fieldnames or []
                    missing = REQUIRED_COLUMNS - set(headers)
                    if missing:
                        raise ValueError(f"Colonnes Meteostat manquantes : {', '.join(sorted(missing))}")

                    with tempfile.NamedTemporaryFile(
                        mode="w", encoding="utf-8", newline="", dir=output.parent,
                        prefix=f".{output.name}.", suffix=".tmp", delete=False,
                    ) as temporary_file:
                        temporary_path = Path(temporary_file.name)
                        writer = csv.DictWriter(temporary_file, fieldnames=[*headers, *FLAG_COLUMNS])
                        writer.writeheader()
                        count = 0
                        for row in reader:
                            instant = datetime(
                                int(row["year"]), int(row["month"]), int(row["day"]),
                                int(row["hour"]), tzinfo=timezone.utc,
                            )
                            if not (2025 == instant.year and 5 <= instant.month <= 8):
                                continue
                            row.update(zip(FLAG_COLUMNS, weather_flags(row)))
                            writer.writerow(row)
                            count += 1
        os.replace(temporary_path, output)
        return [*headers, *FLAG_COLUMNS], count
    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)


if __name__ == "__main__":
    headers, count = write_weather_csv()
    for header in headers:
        print(header)
    print(f"{count} heures écrites dans {OUTPUT_FILE}")
    print("soleil=1 indique un ciel peu nuageux (cldc <= 2), pas la lumière du jour.")
