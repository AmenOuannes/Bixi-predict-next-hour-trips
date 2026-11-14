#!/usr/bin/env python3
"""Affiche les en-têtes CSV ou prépare les données de mai à août 2025."""

import argparse
import csv
from datetime import date, datetime, timezone
from pathlib import Path


WORK_START_COLUMN = "duration_start_date"
WORK_END_COLUMN = "duration_end_date"
WORK_ID_COLUMN = "id"
IMPACT_ID_COLUMN = "id_request"
OUTPUT_MARKER = "_filtered_"
PERIOD_START = datetime(2025, 5, 1, tzinfo=timezone.utc)
PERIOD_END = datetime(2025, 9, 1, tzinfo=timezone.utc)
PERIOD_LABEL = "2025-05-01_2025-08-31"
METRO_DATE_COLUMN = "Jour calendaire"
METRO_SOURCE_NAME = "Incidents métro.xls"


def parse_datetime(value: str) -> datetime:
    """Lit une date ISO-8601 et convertit une date sans fuseau en UTC."""
    parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return parsed.astimezone(timezone.utc)


def process_work_csv(source: Path) -> tuple[Path, set[str], int]:
    """Garde les travaux actifs de mai à août 2025 et borne leurs dates."""
    output = source.with_name(f"{source.stem}{OUTPUT_MARKER}{PERIOD_LABEL}.csv")
    last_period_second = datetime(2025, 8, 31, 23, 59, 59, tzinfo=timezone.utc)
    kept_rows = 0
    work_ids: set[str] = set()

    with source.open("r", encoding="utf-8-sig", newline="") as input_file:
        reader = csv.DictReader(input_file)
        required = {WORK_START_COLUMN, WORK_END_COLUMN, WORK_ID_COLUMN}
        missing = required - set(reader.fieldnames or [])
        if missing:
            raise ValueError(f"{source} ne contient pas les colonnes : {', '.join(sorted(missing))}.")

        with output.open("w", encoding="utf-8", newline="") as output_file:
            writer = csv.DictWriter(output_file, fieldnames=reader.fieldnames)
            writer.writeheader()
            for row in reader:
                try:
                    start = parse_datetime(row[WORK_START_COLUMN])
                    end = parse_datetime(row[WORK_END_COLUMN])
                except (TypeError, ValueError):
                    continue
                if start >= PERIOD_END or end < PERIOD_START:
                    continue

                if start < PERIOD_START:
                    row[WORK_START_COLUMN] = PERIOD_START.isoformat().replace("+00:00", "Z")
                if end >= PERIOD_END:
                    row[WORK_END_COLUMN] = last_period_second.isoformat().replace("+00:00", "Z")
                writer.writerow(row)
                kept_rows += 1
                if row[WORK_ID_COLUMN]:
                    work_ids.add(row[WORK_ID_COLUMN])

    return output, work_ids, kept_rows


def process_impact_csvs(directory: Path, work_ids: set[str]) -> list[tuple[Path, int]]:
    """Garde les impacts liés aux travaux qui chevauchent mai à août 2025."""
    results = []
    for path in sorted(directory.glob("*.csv")):
        if OUTPUT_MARKER in path.stem:
            continue
        with path.open("r", encoding="utf-8-sig", newline="") as csv_file:
            reader = csv.DictReader(csv_file)
            if IMPACT_ID_COLUMN not in (reader.fieldnames or []):
                continue
            output = path.with_name(f"{path.stem}{OUTPUT_MARKER}{PERIOD_LABEL}.csv")
            count = 0
            with output.open("w", encoding="utf-8", newline="") as output_file:
                writer = csv.DictWriter(output_file, fieldnames=reader.fieldnames)
                writer.writeheader()
                for row in reader:
                    if row.get(IMPACT_ID_COLUMN, "") in work_ids:
                        writer.writerow(row)
                        count += 1
        results.append((output, count))
    return results


def process_metro_csv(directory: Path) -> tuple[Path, int]:
    """Extrait les incidents métro du 1er mai au 31 août 2025 en CSV standard."""
    source = directory / METRO_SOURCE_NAME
    if not source.is_file():
        raise ValueError(f"fichier métro introuvable : {source}")

    output = directory / f"Incidents métro{OUTPUT_MARKER}{PERIOD_LABEL}.csv"
    period_start = date(2025, 5, 1)
    period_end = date(2025, 8, 31)
    count = 0

    with source.open("r", encoding="utf-8-sig", newline="") as input_file:
        reader = csv.reader(input_file, delimiter=";")
        next(reader, None)  # Ligne de description du fichier source.
        headers = next(reader, None)
        if not headers or METRO_DATE_COLUMN not in headers:
            raise ValueError(f"{source} ne contient pas la colonne {METRO_DATE_COLUMN}.")
        date_index = headers.index(METRO_DATE_COLUMN)

        with output.open("w", encoding="utf-8", newline="") as output_file:
            writer = csv.writer(output_file)
            writer.writerow(headers)
            for row in reader:
                if len(row) <= date_index:
                    continue
                try:
                    incident_date = date.fromisoformat(row[date_index])
                except ValueError:
                    continue
                if period_start <= incident_date <= period_end:
                    writer.writerow(row)
                    count += 1

    return output, count


def process_period(directory: Path) -> list[tuple[Path, int]]:
    """Traite les CSV de travaux et leurs impacts, sans modifier les sources."""
    works_files = []
    for path in sorted(directory.glob("*.csv")):
        if OUTPUT_MARKER in path.stem:
            continue
        with path.open("r", encoding="utf-8-sig", newline="") as csv_file:
            headers = next(csv.reader(csv_file), [])
        if {WORK_START_COLUMN, WORK_END_COLUMN, WORK_ID_COLUMN}.issubset(headers):
            works_files.append(path)

    if not works_files:
        raise ValueError(f"aucun CSV de travaux trouvé dans {directory}")

    results = []
    all_work_ids: set[str] = set()
    for source in works_files:
        output, work_ids, count = process_work_csv(source)
        results.append((output, count))
        all_work_ids.update(work_ids)

    results.extend(process_impact_csvs(directory, all_work_ids))
    results.append(process_metro_csv(directory))
    return results


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Affiche les en-têtes CSV ou prépare les travaux de mai à août 2025."
    )
    parser.add_argument(
        "directory",
        nargs="?",
        type=Path,
        default=Path(__file__).parent / "datasets",
        help="Dossier des CSV (défaut : ./datasets)",
    )
    parser.add_argument("--period-2025", action="store_true", help="Crée les CSV filtrés de mai à août 2025.")
    args = parser.parse_args()

    if args.period_2025:
        try:
            results = process_period(args.directory)
        except ValueError as error:
            parser.error(str(error))
        for output, count in results:
            print(f"{output}: {count:,} lignes conservées")
        return

    files = sorted(args.directory.glob("*.csv"))
    if not files:
        parser.error(f"aucun fichier CSV trouvé dans {args.directory}")

    for path in files:
        with path.open("r", encoding="utf-8-sig", newline="") as csv_file:
            headers = next(csv.reader(csv_file), [])

        print(f"\n{path.name} ({len(headers)} colonnes)")
        for header in headers:
            print(f"- {header}")


if __name__ == "__main__":
    main()
