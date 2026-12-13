# BIXI Montréal: predicting next-hour bike trips

Can we forecast how many bikes leave and arrive at each BIXI station in the next hour?
This project answers with three model families on **8.46 million trips** (May–August 2025, 1,169 stations).
It also tests an experimental idea: inferring "is a bike available?" from trip flows alone.

![The BIXI research route](assets/readme/research-route.svg)

## Results at a glance

### 1. Trip forecasts: the LSTM beats the simple baselines

Test split, mean absolute error (MAE) in trips per station-hour, **departures**, lower is better.
LSTM rows are the mean of 3 seeds.

| Model | MAE | Change vs. repeat last hour |
| --- | ---: | ---: |
| Repeat last hour (baseline) | 1.649 | n/a |
| Same hour yesterday (baseline) | 1.720 | +4% |
| LSTM, history only | 1.266 | −23% |
| **LSTM + forecast weather and calendar** | **1.204** | **−27%** |

![Test MAE by model](assets/lstm/lstm-test-mae.png)

Source: [`results/lstm/experiences.csv`](results/lstm/experiences.csv). Chart code: [`make-figures.py`](make-figures.py).

Things to know:

- On the share of predictions within ±1 trip, the LSTM and the repeat-last-hour baseline are about equal (67.0% and 66.9%). The gain is mostly on larger counts.
- The weather in the best LSTM is a **simulated forecast** (real weather plus random errors), not archived forecasts.
- The two LSTMs differ in inputs and output layer, so the 0.06 gap is not a clean measure of "the value of weather".

### 2. Other methods, evaluated on their own protocol

These are **not** comparable with the LSTM table. They use different splits and baselines.

| Method | Protocol | Departures MAE | Baseline MAE |
| --- | --- | ---: | ---: |
| Random forest (best of 5 configurations) | Train May–July, test from Aug 1 | 1.377 | 1.651 (same hour, previous week) |
| Random forest, no weather | Same | 1.376 | 1.651 |
| Vanilla RNN (best of 10 configurations) | Chronological 70/15/15 split | 1.269 | 1.649 (repeat last hour) |

- Adding weather did not help the random forest (1.377 with, 1.376 without).
- For the RNN, a 24-hour window beat 6 and 12 hours.

Sources: [`results/random_forest/`](results/random_forest/), [`results/rnn-optimise/visualization/`](results/rnn-optimise/visualization/).

### 3. Availability signals: a weak, unverified hypothesis

There are no bike-count data, so availability cannot be measured here. Instead, k-means (k = 4) clusters stations using the LSTM forecast and recent net flow (departures − arrivals). The clusters are mapped to three groups by rules.

| Group (test) | Share of rows | Mean actual next-hour net flow |
| --- | ---: | ---: |
| Possibly empty | 18.9% | +1.13 trips |
| Uncertain | 61.9% | −0.02 trips |
| Likely available | 19.2% | −1.02 trips |

![Groups separate the next-hour net flow](assets/clusters/group-separation.png)

**This is not an availability accuracy.** The groups follow the flow signal and partly reuse it as an input. Only 51% of "possibly empty" rows have a positive actual net flow. About 62% of rows stay "uncertain". Details and limits: [`SPEC-availability-pipeline.md`](SPEC-availability-pipeline.md).

All test numbers are **descriptive**: the test split was viewed during development, and model choice used validation data.

## How it works

1. **Clean the data.** Filter BIXI trips, Meteostat weather, road works and STM metro incidents to May–August 2025 (`filter-data.py`).
2. **Build station-hour rows.** One row per station and hour, including quiet hours, with calendar, weather, works within 500 m and metro outages (`build-station-hour-dataset.py`).
3. **Make 24-hour windows.** Each sample is 24 hours of history plus information about the target hour (`build-sequence-dataset.py`).
4. **Split by time.** 70/15/15 by target hour, with a gap of one window at each boundary so no input overlaps another split (`split-sequence-dataset.py`).
5. **Train and compare.** Random forest, vanilla RNN, LSTM. Pick models on validation data. Compare against repeat-last-hour baselines.
6. **Explore availability.** Cluster the frozen LSTM output into flow groups and verify stability (`station_clusters.py`, `availability_rules.py`, `verify_pipeline.py`).

More detail: [methods](docs/methods.md), [all results](docs/results.md), [reproduce](docs/reproduce.md), [dataset guide](datasets/README.md).

## Limits

- One summer (May–August 2025). Winter behavior is unknown.
- Weather forecasts are simulated.
- Hourly totals only. The model does not know the order of trips inside an hour.
- BIXI staff rebalancing is invisible in trip data.

## Repository map

| Path | Content |
| --- | --- |
| `datasets/` | Dataset guide and the hourly CSV (Git LFS). |
| `notebooks/` | Random forest and RNN notebooks. |
| `results/` | Saved metrics, model checkpoints and cluster outputs. |
| `assets/` | Charts. `assets/affiche/` holds large-font poster versions. |
| `*.py` | Pipeline, training and chart scripts. Tests are `test_*.py`. |

## Quick start

```sh
python3 -m pip install -r requirements.txt
python3 -m unittest discover -p "test_*.py"
```

The full data pipeline and the no-retraining reruns are in [docs/reproduce.md](docs/reproduce.md).
