# Results

All test numbers are **descriptive**: the test split was viewed during development.
Model selection used validation data. Departures MAE is in trips per station-hour.

## LSTM (3 seeds, mean)

Source: [`results/lstm/experiences.csv`](../results/lstm/experiences.csv).

| Model | MAE | RMSE | Exact | Within ±1 | MAE when raining |
| --- | ---: | ---: | ---: | ---: | ---: |
| Repeat last hour | 1.649 | 3.200 | 46.7% | 66.9% | 1.269 |
| Same hour yesterday | 1.720 | 3.373 | 46.6% | 66.4% | 1.804 |
| `LSTM_initial` | 1.266 | 2.446 | 50.3% | 65.8% | 1.077 |
| `B_prevision` | 1.204 | 2.336 | 51.6% | 67.0% | 1.013 |

| Chart | Content |
| --- | --- |
| ![MAE](../assets/lstm/lstm-test-mae.png) | Test MAE. |
| ![By hour](../assets/lstm/lstm-mae-by-hour.png) | Departure MAE by hour of day. |
| ![By condition](../assets/lstm/lstm-mae-by-condition.png) | MAE on dry, rainy and metro-outage hours. |
| ![Station](../assets/lstm/lstm-station-departures.png) | Actual and predicted departures, busiest test station. |

## Vanilla RNN (departures, test, one run per configuration)

Source: [`results/rnn-optimise/visualization/test-evaluation-c73c1cf6579f.csv`](../results/rnn-optimise/visualization/test-evaluation-c73c1cf6579f.csv).

| Configuration | MAE |
| --- | ---: |
| Best: window 24 h, 1 layer, 64 units, LR 0.0003 | 1.269 |
| Window 24 h, 1 layer, 32 units, LR 0.001 | 1.283 |
| Window 12 h | 1.356 |
| Window 6 h | 1.438 |
| Repeat last hour | 1.649 |

## Random forest (departures, test from August 1)

Source: [`results/random_forest/`](../results/random_forest/).

| Variant | Best MAE | Config 5 (worst) MAE |
| --- | ---: | ---: |
| With weather | 1.377 | 2.841 |
| Without weather | 1.376 | 2.891 |
| Baseline, same hour previous week | 1.651 | n/a |

Weather did not improve the forest. Shallow trees with `log2` features (config 5) did badly.

## Availability groups (test)

Source: [`results/clusters/verification.json`](../results/clusters/verification.json).

| Check | Value |
| --- | ---: |
| Rows | 485,135 |
| Possibly empty / uncertain / likely available | 18.9% / 61.9% / 19.2% |
| Mean actual net flow in those groups | +1.13 / −0.02 / −1.02 trips |
| Possibly empty rows with positive actual net flow | 51.4% |
| Likely available rows with positive actual net flow | 34.0% |
| Agreement with a refit, other seed (ARI) | 0.47 |
| Rows with zero activity in 24 h, labeled uncertain | 100% |

| Figure | Shows |
| --- | --- |
| ![Scatter](../assets/clusters/cluster-scatter.png) | One panel per group. |
| ![By hour](../assets/clusters/group-by-hour.png) | Shortage risk peaks in the daytime. |
| ![Architecture](../assets/clusters/pipeline-architecture.png) | The pipeline. |

The separation check is partly circular, because predicted net flow is a cluster feature. It does not show that a station is empty.
