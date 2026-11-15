# BIXI dataset: May–August 2025

This folder contains source data and filtered data for the hourly BIXI model.
The period is May 1 through August 31, 2025, inclusive. BIXI timestamps are
Unix milliseconds. The hourly output uses the `America/Montreal` time zone.

## Source data

| File | Use |
| --- | --- |
| `DonneesOuvertes2025_010203040506070809101112_filtered_2025-05-01_2025-08-31.csv` | BIXI trip records for the period. |
| `entraves-travaux-en-cours.csv` | Municipal work records, dates, and coordinates. |
| `impacts-entraves-travaux-en-cours.csv` | Work impacts linked by work ID. |
| `Incidents métro.xls` | Metro incident records. Exploratory data only; not used in the BIXI model dataset. |
| Meteostat hourly endpoint | `https://data.meteostat.net/hourly/2025/71627.csv.gz`; station `71627` is Montréal–Trudeau Airport. |

## Filter data

Run from the repository root:

```sh
python3 filter-data.py
```

Use `--weather-only` to refresh only the Meteostat CSV and its median-based
`chaud` flag. This mode does not change the other filtered files.

Use `--bixi-source PATH` to select a raw BIXI CSV. Without it, the script uses
an unfiltered `DonneesOuvertes*.csv` if one is present. Otherwise, it uses the
existing period-filtered file. Filtering that period file cannot restore trips
that are not in the file.

The script writes these outputs:

| Output | Rule |
| --- | --- |
| `DonneesOuvertes2025_010203040506070809101112_filtered_2025-05-01_2025-08-31.csv` | Keep trips whose start time is within the period. |
| `entraves-travaux-en-cours_filtered_2025-05-01_2025-08-31.csv` | Keep works active in any part of the period. Clip start and end dates to the period. |
| `impacts-entraves-travaux-en-cours_filtered_2025-05-01_2025-08-31.csv` | Keep impacts whose `id_request` matches an included work `id`. |
| `Incidents métro_filtered_2025-05-01_2025-08-31.csv` | Keep incidents with a calendar date in the period. Preserve all incident types. |
| `meteo-montreal-2025-05-01_2025-08-31.csv` | Fetch Meteostat hourly data and keep hours in the period. |

Weather flags:

- `pluie=1` when `prcp > 0 mm`; otherwise `0`.
- `soleil=1` when cloud cover `cldc <= 2` on Meteostat's 0–8 scale. This means low cloud cover, not measured sunshine or daylight.
- Calculate the median of all available hourly `temp` values in May–August 2025.
- `chaud=1` when `temp >= median`; otherwise `0`. The current threshold is 20.2 °C.
- Missing weather measurements produce empty flags, not zero.

Each output is written to a temporary file first. A completed output replaces
the previous output. The source files stay unchanged.

## Build hourly BIXI data

Run after filtering:

```sh
python3 build-station-hour-dataset.py
```

This creates `bixi-stations-heures-mai-aout-2025.csv`. It has one row for every
observed station and every local hour in the period, including hours with no
trips.

| Column | Meaning |
| --- | --- |
| `station`, `arrondissement` | Station name and borough. |
| `heure` | Start of the local hour, with UTC offset. |
| `arrivees_heure_precedente`, `departs_heure_precedente` | Trip counts from the previous local hour. Empty for the first hour. |
| `pluie`, `soleil`, `chaud` | Weather flags from the previous UTC hour. |
| `travaux` | `true` if a work site is within 2 km, active during this hour, and has `load_date` no later than the hour start. Distance uses the Haversine great-circle formula. |
| `arrivees_cette_heure`, `departs_cette_heure` | Targets: trip counts in the current hour. |

Metro incidents do not set `travaux`. A future metro feature could identify
delay, partial service interruption, or station-closure records. Exclude
unrelated customer and security incidents. Keep this feature separate from
road-work data.

## Current output counts

The current filtered files contain 8,457,981 BIXI trips, 60 work records,
57 linked impacts, 1,538 metro incidents, and 2,952 weather hours. The current
hourly dataset contains 1,169 stations and 3,450,888 station-hour rows. Weather
is missing for the final three hours of August 31; those cells are empty.

## Visualize hourly data

Run from the repository root:

```sh
python3 visualize-station-hour-data.py
```

The script reads the hourly CSV in one streaming pass and writes three SVG files
to the repository's `assets/` directory:

- `stations-zero-activite-par-heure.svg`: hourly percentage with zero arrivals and zero departures on August 1, 2025.
- `stations-zero-activite-deux-heures.svg`: hourly percentage with zero arrivals and departures in this hour and the previous hour on August 1, 2025. The first hour is excluded.
- `deplacements-par-conditions.svg`: departure and arrival totals grouped by `soleil`, `chaud`, `pluie`, and nearby `travaux`, each grouped by flag value 0 or 1. Missing weather flags are excluded.

The conditions chart labels each `chaud` group with the median threshold.
`chaud=0` means below the median; `chaud=1` means at or above the median.
`travaux=1` means active works within 2 km.
