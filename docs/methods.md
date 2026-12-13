# Methods

## Data

| Source | Use |
| --- | --- |
| BIXI open trip records | Arrivals and departures per station and hour. |
| Meteostat (Montréal–Trudeau, station 71627) | Rain, cloud, temperature, wind, humidity. |
| City works and impacts | Works within 500 m and 2 km of each station. |
| STM metro incidents and GTFS | Metro interruptions of at least 10 minutes on a line with a station within 500 m. |

Period: May 1 – August 31, 2025. Hourly rows use the `America/Montreal` time zone.
The final dataset has 1,169 stations and 3,450,888 station-hour rows.
Column definitions are in [`datasets/README.md`](../datasets/README.md).

## Task

For a station and a target hour, predict **arrivals** and **departures** in that hour, from the previous 24 hours.
Metrics: mean absolute error (MAE) in trips, RMSE, share of exact rounded predictions, share within ±1 trip.

## Splits

- LSTM and RNN: chronological 70/15/15 by target hour. All stations of an hour go to the same split. A gap of one window (24 h) is dropped at each boundary.
- Random forest: train May–July, test from August 1.
- LSTM and RNN: models are chosen on validation data.
- Random forest: the notebook scores all 5 configurations on the August test period, so "best of 5" is selected on test data. Treat it as exploratory.
- The test split was viewed during development, so all test scores are descriptive.

## Baselines

| Baseline | Used by |
| --- | --- |
| Repeat the last hour | LSTM and RNN tables. |
| Same hour yesterday | LSTM table. |
| Same hour, previous week | Random forest table. |

## Models

| Model | Summary | Code |
| --- | --- | --- |
| Random forest | Scikit-learn pipeline, random search over 5 configurations, with and without weather. | `notebooks/bixi_random_forest.ipynb` |
| Vanilla RNN | Staged search: window (6, 12, 24 h), then width and depth, then learning rate. Selected by validation MAE. | `bixi_prediction/models/compare.py`, `bixi_prediction/models/search.py` |
| LSTM `LSTM_initial` | 7 window features, 32 hidden units, linear output. | `bixi_prediction/models/lstm_experiments.py` |
| LSTM `B_prevision` | Window arrivals and departures, plus target-hour calendar and a **simulated weather forecast**, joined in a 32-unit ReLU layer. 3 seeds. | `bixi_prediction/models/lstm_experiments.py` |

Forecast noise (shared by all stations in an hour): temperature ±1.5 °C, wind ±5 km/h, humidity ±8%, cloud ±1.5 oktas. Rain is missed in 30% of rainy hours and announced in 5% of dry hours.

## Availability pipeline (experimental)

No bike-count data exists, so availability is **inferred**.

1. Freeze the `B_prevision` seed 2 LSTM and predict arrivals and departures.
2. Build 8 features per row: predicted flows, predicted net flow, observed net flow over 3 h and 24 h, activity over 24 h, hour of day.
3. Fit mini-batch k-means (k = 4) on the train split.
4. Rules label each cluster: *possibly empty* (sustained net departures), *likely available* (sustained net arrivals), or *uncertain*.
5. Verify determinism, group stability, edge cases and the separation of actual next-hour net flow.

Full specification and a rejected alternative: [`SPEC-availability-pipeline.md`](../SPEC-availability-pipeline.md).
