# Spec: next-hour bike availability pipeline

Status: implemented, verified on May–August 2025 data. Last update: 2026-12-05.

## Goal

For a station and a target hour, answer: **is a bike likely available?** (yes / no, plus an uncertain flag).

No bike-count or empty-dock data exists in this project. Availability is therefore **inferred**
from trip flows with unsupervised learning. The result is a hypothesis about flow patterns, not a measured fact.

## Architecture

![Architecture](assets/clusters/pipeline-architecture.svg)

| Stage | What it does | File |
| --- | --- | --- |
| 1. Inputs | Last 24 h of arrivals and departures, calendar of the target hour, forecast weather of the target hour. | `bixi_prediction/data/flow_inputs.py` |
| 2. Frozen LSTM | `B_prevision` seed 2 predicts expected arrivals and departures. Not retrained. | `bixi_prediction/models/frozen.py` |
| 3. Clusters | Mini-batch k-means (k = 4), fitted on the train split only, no labels. | `bixi_prediction/availability/clusters.py` |
| 4. Rules | Groups the clusters into three availability groups and gives the yes/no answer. | `bixi_prediction/availability/rules.py` |
| 5. Verification | Count error, determinism, drift, stability, edge cases. | `bixi_prediction/availability/verify.py` |
| 6. Charts | The 4 figures below. | `bixi_prediction/reporting/cluster_figures.py` |

### Decisions

- **LSTM checkpoint:** `results/lstm/modeles/B_prevision_graine2.pt` (SHA-256 `152f2348…3261`). Chosen by the lowest validation loss among `B_prevision` seeds, not by test results. `bixi_prediction/availability/verify.py` stops if the hash changes.
- **Forecast weather:** the same simulated forecast errors as in `run-experiments.py` (seed 2). They are not archived forecasts.
- **Cluster features (8):** predicted arrivals, predicted departures, predicted net flow, observed net flow of the last 3 h and 24 h, activity of the last 24 h, hour of day (sin, cos). Net flow = departures − arrivals. No actual flow of the target hour is used.
- **Number of clusters:** k = 4. The silhouette score is about 0.2 for k = 4 to 10 and does not separate them, so k = 4 was kept for simplicity.

### Rules (`bixi_prediction/availability/rules.py`)

Applied to each cluster center. `NET_THRESHOLD = 0.25` (signed-log units).

| Group | Condition | Answer |
| --- | --- | --- |
| `possibly_empty` | Predicted, 3 h and 24 h net flow all > +0.25 (sustained net departures) | No bike |
| `likely_available` | The same three values all < −0.25 (sustained net arrivals) | Bike |
| `uncertain` | Every other cluster (low activity) | Bike, with the uncertain flag |

`UNCERTAIN_ANSWER = True` is an assumption, not a finding. A quiet station with bikes and an empty one look the same in trip data.

## Results

Test split, seed 2. The test split was already viewed for the LSTM, so numbers are descriptive.

| Check | Train | Validation | Test |
| --- | --- | --- | --- |
| LSTM MAE, arrivals / departures | 1.14 / 1.14 | 1.26 / 1.26 | 1.22 / 1.21 |
| Possibly empty | 18.1% | 20.0% | 18.9% |
| Uncertain | 64.3% | 59.7% | 61.9% |
| Likely available | 17.6% | 20.4% | 19.2% |
| Answer "bike available" | 81.9% | 80.0% | 81.1% |
| Agreement with a refit, other seed (ARI) | 0.56 | 0.64 | 0.47 |
| Same input gives same output | yes | yes | yes |

Mean **actual** next-hour net flow by group (departures − arrivals, trips):

| Group | Train | Validation | Test |
| --- | --- | --- | --- |
| Possibly empty | +1.15 | +1.22 | +1.13 |
| Uncertain | −0.02 | −0.02 | −0.02 |
| Likely available | −1.05 | −1.08 | −1.02 |

Edge cases (test): all rows with zero activity in the last 24 h (14.3%) are uncertain. Rows with sustained net departures are answered "no bike" 94.7% of the time. 4,676 rows have no forecast weather (the last hours of August 31), and 78.5% of them are uncertain.

### Figures (4)

| Figure | Shows |
| --- | --- |
| ![Architecture](assets/clusters/pipeline-architecture.svg) | The pipeline, from inputs to the yes/no answer. |
| ![Scatter](assets/clusters/cluster-scatter.svg) | One panel per group: red leaves, green arrives, grey is quiet. |
| ![Separation](assets/clusters/group-separation.svg) | The groups separate the real next-hour net flow. |
| ![By hour](assets/clusters/group-by-hour.svg) | Shortage risk peaks in the daytime; nights are almost all uncertain. |

## Alternative tested and rejected: 2 clusters with a confidence score

Two clusters (net departures vs net arrivals) on activity-scaled flow features, with a score from the distance to the two centers.
It ranked the real next-hour net flow worse than the current pipeline (Spearman 0.073 vs 0.174 on test).
Its confidence was wrong for quiet stations: a row with no flow scored -0.68, which reads as "clearly available".
Distance to the centers measures which side a row is on, not how much evidence it has.
The code and charts were removed. A fix would need an evidence term, so zero-flow rows get low confidence.

## How to read the results

- **The stable part:** group shares barely change between train, validation and test. The groups follow the net-flow signal.
- **The separation is real but modest.** Mean net flow has the expected sign in each group. Even so, only 51% of "possibly empty" rows have a positive actual net flow, and 34% of "likely available" rows do too. The rule is a weak signal, not a detector.
- **The separation check is partly circular.** The predicted net flow is a cluster feature and it is correlated with the actual net flow. This shows the groups track flow. It does not show that a station is empty.
- **The cluster boundaries are only moderately stable** (ARI 0.47–0.64). The group shares are stable, but individual rows near a boundary can change group after a refit.
- **About 62% of rows are uncertain.** The model only commits where one direction of flow is sustained. For the quiet majority, "bike available" is a default.

## Limits

- No availability accuracy can be reported: there are no bike-count observations.
- The LSTM predicts hourly totals, not the order of trips inside the hour, so the answer is not exact at the 60-minute mark.
- Data covers May–August 2025 only. Winter behavior is unknown.
- The weather forecast is simulated.
- Rebalancing by BIXI staff is invisible in trip data and can empty or fill a station without any trip.

## Reproduce (no retraining)

```sh
python3 station_clusters.py        # fit clusters on the train split -> results/clusters/
python3 availability_rules.py      # write groupes_grappes.csv
python3 verify_pipeline.py         # write verification.json
python3 make-cluster-figures.py --png   # write assets/clusters/
```

Requires `datasets/bixi-stations-heures-mai-aout-2025.csv` and the saved LSTM checkpoint.
Outputs: `results/clusters/` (`station_clusters.joblib`, `profil_grappes.csv`, `groupes_grappes.csv`, `verification.json`).

## Next steps if availability data becomes available

1. Add timestamped bike counts per station (for example from the BIXI live feed).
2. Measure the groups against real empty-station events (precision, recall, Brier score).
3. Replace the uncertain default with a measured answer, and refit the rules.
